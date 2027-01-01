#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_common.h"
#include "moe_mul1_pool.h"

#include <c10/util/Exception.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <utility>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#else
// min/max macro suppression is handled globally (-DNOMINMAX in setup.py)
#include <windows.h>
#pragma comment(lib, "Synchronization.lib")   // WaitOnAddress / WakeByAddressAll (Pool)
#endif

namespace exl3_moe_cpu {

// -------------------------------------------------------------------------------------------
//   Thread pool (persistent, spin-parked; master participates as worker 0)
// -------------------------------------------------------------------------------------------

// Physical-core-first CPU ordering: one logical CPU per distinct physical core, SMT siblings
// appended after. Pinning the workers to it keeps two of them off one physical core and, with
// the host process confined to the reserved core (EXL3_MOE_HOST_CORES), off the host's threads:
// a worker that shares a core with other work is the straggler at every per-phase barrier. A
// floating pool relies on the scheduler keeping the layout apart, which holds on some
// hosts and fails badly on others (small L3 domains, VM guests), while a pinned layout can
// only lose to whatever else lands on its cores, so pinning is the default (EXL3_MOE_CPU_PIN=0
// floats the workers; the reserved core and the host confinement stay in effect either way).
//
// Linux: entries are plain logical CPU indices (as taken by CPU_SET). Windows: entries encode
// (processor group << 16) | bit-within-group, decoded by Pool::pin_self -- SetThreadAffinityMask
// only addresses the calling thread's current group, so systems with more than 64 logical
// processors (multiple processor groups) need the group-aware SetThreadGroupAffinity instead.
// n_phys counts the physical-core prefix of order (entries before the first SMT sibling).
#ifdef __linux__
CoreOrder physical_core_order()
{
    std::vector<int> order;
    std::map<std::pair<int, int>, int> seen;
    std::vector<int> smt_siblings;
    std::map<int, std::vector<int>> siblings;
    std::map<std::pair<int, int>, std::vector<int>> llc_cores;
    const char* spread_env = std::getenv("EXL3_MOE_CPU_SPREAD");
    const bool spread = spread_env && spread_env[0] == '1';
    bool have_llc = true;
    const int ncpu = static_cast<int>(std::thread::hardware_concurrency());
    for (int cpu = 0; cpu < ncpu; ++cpu)
    {
        auto read_int = [&](const char* file) -> int {
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/" + file);
            int v = -1;
            f >> v;
            return v;
        };
        const int core_id = read_int("topology/core_id");
        const int pkg_id = read_int("topology/physical_package_id");
        if (core_id < 0) { order.push_back(cpu); have_llc = false; continue; }   // topology unreadable: fall back
        auto key = std::make_pair(pkg_id, core_id);
        if (seen.find(key) == seen.end())
        {
            seen[key] = cpu;
            order.push_back(cpu);
            if (spread)
            {
                int llc_id = -1;
                for (int index = 0; index < 8; ++index)
                {
                    const std::string path = "cache/index" + std::to_string(index);
                    const int level = read_int((path + "/level").c_str());
                    if (level < 0) break;
                    if (level == 3) { llc_id = read_int((path + "/id").c_str()); break; }
                }
                if (pkg_id < 0 || llc_id < 0) have_llc = false;
                llc_cores[{pkg_id, llc_id}].push_back(cpu);
            }
        }
        else
        {
            smt_siblings.push_back(cpu);
            siblings[seen[key]].push_back(cpu);
        }
    }
    // With a reduced pool, contiguous CPU IDs can confine all workers to only one or two
    // CCDs. Opt-in round-robin placement uses each L3 domain before adding more cores to
    // any one domain. Keep the SMT suffix in the same physical-core order: the host-core
    // reservation in moe_cpu_affinity.py uses that correspondence. This does not place
    // memory across NUMA nodes; multi-socket hosts must benchmark their own allocation.
    if (spread && have_llc && llc_cores.size() > 1)
    {
        order.clear();
        for (size_t round = 0;; ++round)
        {
            bool added = false;
            for (const auto& domain : llc_cores)
                if (round < domain.second.size())
                {
                    order.push_back(domain.second[round]);
                    added = true;
                }
            if (!added) break;
        }
        smt_siblings.clear();
        for (int cpu : order)
            smt_siblings.insert(smt_siblings.end(), siblings[cpu].begin(), siblings[cpu].end());
    }
    const int n_phys = static_cast<int>(order.size());
    order.insert(order.end(), smt_siblings.begin(), smt_siblings.end());
    return { order, n_phys };
}
#else
CoreOrder physical_core_order()
{
    std::vector<int> order, smt_siblings;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return {};
    std::vector<char> buf(len);
    auto* first_rec = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, first_rec, &len)) return {};
    size_t off = 0;
    while (off < len)
    {
        auto* rec = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
        if (rec->Relationship == RelationProcessorCore)
        {
            bool first = true;
            for (WORD g = 0; g < rec->Processor.GroupCount; ++g)
            {
                const GROUP_AFFINITY& ga = rec->Processor.GroupMask[g];
                for (int bit = 0; bit < 64; ++bit)
                {
                    if (ga.Mask & (KAFFINITY(1) << bit))
                    {
                        const int enc = (static_cast<int>(ga.Group) << 16) | bit;
                        if (first) { order.push_back(enc); first = false; }
                        else smt_siblings.push_back(enc);
                    }
                }
            }
        }
        off += rec->Size;
    }
    const int n_phys = static_cast<int>(order.size());
    order.insert(order.end(), smt_siblings.begin(), smt_siblings.end());
    return { order, n_phys };
}
#endif

namespace {

inline bool pin_threads_enabled()
{
    static const bool v = [] {
        const char* e = std::getenv("EXL3_MOE_CPU_PIN");
        return !(e && *e == '0');
    }();
    return v;
}

// Pool self-test hook (tests/moe_cpu/test_pool_stress.py):
// Drives the pool with a participant count alternating between `small` and the full pool, with
// `threads` workers (oversubscribe to force preemption inside the dispatch handshake). Every
// dispatch must run each participant exactly once, no non-participant at all, and run() must not
// return while a participant is still inside the function. Returns the number of anomalies.
struct PoolStressCtx
{
    std::atomic<int>* runs;
    std::atomic<int>* active;
    int spin;
};

void pool_stress_fn(void* c, int idx, int nw)
{
    (void) nw;
    auto* s = (PoolStressCtx*) c;
    s->active->fetch_add(1, std::memory_order_acq_rel);
    s->runs[idx].fetch_add(1, std::memory_order_acq_rel);
    volatile uint64_t x = (uint64_t) idx;
    for (int i = 0; i < s->spin * (1 + (idx % 7)); ++i)
        x = x * 6364136223846793005ull + 1442695040888963407ull;
    s->active->fetch_sub(1, std::memory_order_acq_rel);
}

} // namespace

void Pool::pin_self(int idx)
{
    if (core_order.empty()) return;
    const int enc = core_order[(pin_base + idx) % core_order.size()];
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(enc, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    GROUP_AFFINITY ga{};
    ga.Group = static_cast<WORD>(enc >> 16);
    ga.Mask = KAFFINITY(1) << (enc & 0xffff);
    SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
#endif
}

// seen: the dispatch word at spawn time, which belongs to a run that already completed
void Pool::worker_loop(int idx, uint64_t seen)
{
    pin_self(idx);
    int idle = 0;
    std::chrono::steady_clock::time_point idle_since{};
    // Spin budget in wall-clock time rather than fixed PAUSE count: PAUSE is ~140 cycles on
    // Intel P-cores and ~65 on Zen 4/5, but only ~5-15 cycles on hybrid E-cores where a fixed
    // 65536-iteration spin parks in ~0.2 ms and triggers an OS wake-up on every layer. Clock
    // sampling starts only after 4096 PAUSEs so hot intra-layer phase transitions pay zero
    // clock-read overhead. EXL3_MOE_POOL_SPIN_US overrides (default 4000 us, shorter while other
    // programs compete for the cores, see Pool::check_contention).
    std::chrono::steady_clock::time_point spin_start{};
    bool clock_started = false;
    while (true) {
        const uint64_t g = dispatch.load(std::memory_order_acquire);
        if (g == seen)
        {
            if (idx >= limit.load(std::memory_order_relaxed))
            {
                live.fetch_sub(1, std::memory_order_release);
                return;
            }
            if (++idle < 4096) { cpu_pause(); continue; }
            if (!clock_started)
            {
                spin_start = std::chrono::steady_clock::now();
                clock_started = true;
#ifdef __linux__
                rusage ru;
                if (adaptive_spin && idx < MAX_TRACKED && getrusage(RUSAGE_THREAD, &ru) == 0)
                    preempted[idx].v.store(ru.ru_nivcsw, std::memory_order_relaxed);
#endif
            }
            const std::chrono::microseconds spin_budget(spin_us.load(std::memory_order_relaxed));
            if (spin_budget.count() > 0 && std::chrono::steady_clock::now() - spin_start < spin_budget)
            {
                idle = 0;
                cpu_pause();
                continue;
            }
#ifdef __linux__
            {
                // Nap length by time idle, so the wake penalty stays a small fraction of any gap: a decode step
                // with a long GPU-only window keeps 100 us naps, 10 ms naps only after seconds between requests
                if (idle == 4096) idle_since = std::chrono::steady_clock::now();
                const auto idle_for = std::chrono::steady_clock::now() - idle_since;
                if (idle_for < std::chrono::milliseconds(100)) std::this_thread::sleep_for(std::chrono::microseconds(100));
                else if (idle_for < std::chrono::seconds(2)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                else std::this_thread::sleep_for(std::chrono::milliseconds(10));
                idle = 4096 + 1;
            }
#else
            // Dekker seq_cst handshake with run()/prime() so WakeByAddressAll is skipped while
            // all workers are hot-spinning (saves 2 syscalls/layer) with zero lost wakeups.
            // Never a timed nap on Windows: short sleeps round up to the timer quantum (15.6 ms).
            sleeping.fetch_add(1, std::memory_order_seq_cst);
            if (dispatch.load(std::memory_order_seq_cst) == seen &&
                idx < limit.load(std::memory_order_relaxed))
            {
                uint64_t cmp = seen;
                WaitOnAddress(&dispatch, &cmp, sizeof(uint64_t), INFINITE);
            }
            sleeping.fetch_sub(1, std::memory_order_relaxed);
#endif
            continue;
        }
        idle = 0;
        clock_started = false;
        seen = g;

        // The participant count may sit below this worker's index (pool shrink, or a
        // small-job dispatch cap): surplus workers must not run the function (their
        // (idx, nw) pair indexes out of range) and must not ack, or run() returns before
        // the participating workers have finished. The count travels in the dispatch word
        // itself, so it always belongs to the generation just observed
        const int nw = dispatch_nw(g);
        if (idx < nw)
        {
            fn.load(std::memory_order_relaxed)(ctx, idx, nw);
            done.fetch_add(1, std::memory_order_release);
        }
    }
}

Pool::Pool()
{
    const char* e = std::getenv("EXL3_MOE_POOL_SPIN_US");
    adaptive_spin = !e;
    if (e) max_spin_us = static_cast<int>(std::clamp(std::atoll(e), 0ll, 1000000000ll));
    spin_us.store(max_spin_us, std::memory_order_relaxed);
}

// Called between runs (under g_pool_mutex), so no worker is inside fn. A smaller n retires the
// surplus workers instead of keeping them: every one of them would wake and spin on each
// later dispatch, pinned onto the same cores as the participants (core_order wraps). The
// worker process uses a single pool size, so this only happens when a process changes
// its thread count
void Pool::ensure(int n)
{
    if (pin_threads_enabled() && core_order.empty()) core_order = physical_core_order().order;
    if (spawned > n - 1)
    {
        limit.store(n, std::memory_order_relaxed);
        while (live.load(std::memory_order_acquire) > n - 1)
        {
#ifndef __linux__
            // Repeated: a worker that read the old limit may only now be parking
            WakeByAddressAll(&dispatch);
#endif
            std::this_thread::yield();
        }
        spawned = n - 1;
    }
    limit.store(std::max(n, 1), std::memory_order_relaxed);
    while (spawned < n - 1)
    {
        live.fetch_add(1, std::memory_order_relaxed);
        std::thread(&Pool::worker_loop, this, spawned + 1, dispatch.load(std::memory_order_relaxed)).detach();
        ++spawned;
    }
    num_workers = n;
    pin_self(0);   // worker 0 is the calling thread itself, never goes through worker_loop
}

// A zero-participant generation wakes parked helpers without a completion barrier or
// touching fn/ctx. Helpers may safely skip it if real work is published first.
void Pool::prime()
{
#ifdef __linux__
    dispatch.store((++generation << DISPATCH_NW_BITS), std::memory_order_release);
#else
    dispatch.store((++generation << DISPATCH_NW_BITS), std::memory_order_seq_cst);
    if (sleeping.load(std::memory_order_seq_cst) > 0)
        WakeByAddressAll(&dispatch);
#endif
}

#ifdef __linux__
// Spinning between jobs is paid from a thread's fair share of the CPU. With the cores to itself that costs nothing and
// saves the wake-up, but when other programs want them, a pool that spins all the time has no share left when a job
// arrives, and one worker waiting its turn holds up the layer. Contention shows in how often the scheduler takes the
// core away: the median worker of a 14600K was preempted 3-9 times a second on an idle machine and 49 times or more
// with 4 or more busy processes. The median, since single workers see hundreds on an idle machine too (interrupts,
// a desktop). Called by the dispatching thread
void Pool::check_contention()
{
    using namespace std::chrono;
    static constexpr int SHORT_SPIN_US = 300, PREEMPTED_PER_S = 32, QUIET_WINDOWS = 4;
    const auto now = steady_clock::now();
    const auto window = now - window_start;
    if (window < milliseconds(250)) return;
    const int n = std::min(num_workers, MAX_TRACKED) - 1;
    int64_t delta[MAX_TRACKED];
    for (int i = 0; i < n; ++i)
    {
        const int64_t v = preempted[i + 1].v.load(std::memory_order_relaxed);
        delta[i] = v - window_count[i + 1];
        window_count[i + 1] = v;
    }
    window_start = now;
    if (n < 1 || window > seconds(1)) return;       // counts from before a pause between requests
    std::nth_element(delta, delta + n / 2, delta + n);
    if (delta[n / 2] >= PREEMPTED_PER_S * duration<double>(window).count()) quiet_windows = 0;
    else if (quiet_windows < QUIET_WINDOWS) ++quiet_windows;
    spin_us.store(quiet_windows < QUIET_WINDOWS ? std::min(SHORT_SPIN_US, max_spin_us) : max_spin_us,
                  std::memory_order_relaxed);
}
#endif

// Run fn on workers 0..n-1; returns when all are done (implicit barrier). n_req > 0
// caps the worker count for this run: small jobs (one or two experts) saturate RAM
// bandwidth on a fraction of the pool, and every surplus worker is another straggler
// candidate at the six per-phase barriers
void Pool::run(PoolFn f, void* c, int n_req)
{
    int n = num_workers;
    if (n_req > 0 && n_req < n) n = n_req;
    if (n <= 1) { f(c, 0, 1); return; }
#ifdef __linux__
    if (adaptive_spin) check_contention();
#endif
    ctx = c;
    fn.store(f, std::memory_order_relaxed);
    const uint64_t d0 = done.load(std::memory_order_acquire);
    ++generation;
#ifdef __linux__
    dispatch.store((generation << DISPATCH_NW_BITS) | (uint64_t) n, std::memory_order_release);
#else
    dispatch.store((generation << DISPATCH_NW_BITS) | (uint64_t) n, std::memory_order_seq_cst);
    if (sleeping.load(std::memory_order_seq_cst) > 0)
        WakeByAddressAll(&dispatch);
#endif
    f(c, 0, n);
    while (static_cast<int64_t>(done.load(std::memory_order_acquire) - d0) < n - 1)
        cpu_pause();
}

Pool g_pool;
std::mutex g_pool_mutex;

} // namespace exl3_moe_cpu

// Topology as the pool sees it: physical-core-first order and the physical core count, for the
// Python host's worker-count default and for keeping its own threads on the reserved core(s).
// Reported whether or not the workers themselves are pinned: a floating pool still leaves the
// reserved cores alone on average, and the host on them is still out of the workers' way
std::pair<std::vector<int64_t>, int64_t> exl3_moe_cpu_core_order()
{
    const exl3_moe_cpu::CoreOrder co = exl3_moe_cpu::physical_core_order();
    return { std::vector<int64_t>(co.order.begin(), co.order.end()), co.n_phys };
}

void exl3_moe_cpu_set_core_order(const std::vector<int64_t>& order)
{
    std::lock_guard<std::mutex> lock(exl3_moe_cpu::g_pool_mutex);
    TORCH_CHECK(exl3_moe_cpu::g_pool.spawned == 0, "exl3_moe_cpu_set_core_order: pool threads already spawned");
    TORCH_CHECK(!order.empty(), "exl3_moe_cpu_set_core_order: order must be non-empty");
    exl3_moe_cpu::g_pool.core_order.assign(order.begin(), order.end());
    exl3_moe_cpu::g_pool.pin_base = 0;
}

// Pin this process's pool threads from the first SMT sibling on: a second worker process (an MTP head's) then shares
// the main model's physical cores instead of time-slicing the same LPs. Short of siblings (no SMT, hybrid E-cores) the
// order wraps onto the main pool's LPs, and set_moe_cpu_hot keeps only one pool hot. Call before the pool's first use
void exl3_moe_cpu_pool_pin_siblings()
{
    std::lock_guard<std::mutex> lock(exl3_moe_cpu::g_pool_mutex);
    TORCH_CHECK(exl3_moe_cpu::g_pool.spawned == 0, "exl3_moe_cpu_pool_pin_siblings: pool threads already pinned");
    exl3_moe_cpu::g_pool.pin_base = exl3_moe_cpu::physical_core_order().n_phys;
}

// Prime from the handoff worker before its GPU payload is ready.
void exl3_moe_cpu_pool_prime(int threads)
{
    std::lock_guard<std::mutex> lock(exl3_moe_cpu::g_pool_mutex);
    threads = std::max(1, threads);
    if (exl3_moe_cpu::g_pool.spawned < threads - 1 || exl3_moe_cpu::g_pool.num_workers != threads)
        exl3_moe_cpu::g_pool.ensure(threads);
    exl3_moe_cpu::g_pool.prime();
}

// Exported pool self-test
int64_t exl3_moe_cpu_pool_stress(int threads, int iters, int small, int spin)
{
    std::lock_guard<std::mutex> lock(exl3_moe_cpu::g_pool_mutex);
    exl3_moe_cpu::g_pool.ensure(threads);
    std::vector<std::atomic<int>> runs(threads);
    std::atomic<int> active{0};
    int64_t anomalies = 0;
    for (int it = 0; it < iters; ++it)
    {
        const int n_req = (it & 1) ? small : 0;
        const int n = (n_req > 0 && n_req < threads) ? n_req : threads;
        for (auto& r : runs) r.store(0, std::memory_order_relaxed);
        exl3_moe_cpu::PoolStressCtx c{runs.data(), &active, spin};
        exl3_moe_cpu::g_pool.prime();
        exl3_moe_cpu::g_pool.run(&exl3_moe_cpu::pool_stress_fn, &c, n_req);
        if (active.load(std::memory_order_acquire) != 0) ++anomalies;          // returned early
        for (int i = 0; i < threads; ++i)
        {
            const int r = runs[i].load(std::memory_order_acquire);
            if (i < n ? r != 1 : r != 0) ++anomalies;                           // double / missing / surplus run
        }
    }
    return anomalies;
}

#endif
