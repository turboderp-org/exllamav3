#pragma once

#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <vector>

namespace exl3_moe_cpu {

using PoolFn = void (*)(void* ctx, int worker, int num_workers);

struct CoreOrder
{
    std::vector<int> order;
    int n_phys = 0;
};

CoreOrder physical_core_order();

struct Pool
{
    int spawned = 0;
    // One word per dispatch: generation in the high bits, participant count in the low 16. A
    // worker reads both in a single load, so a worker that was preempted between observing a
    // new generation and reading its participant count can never pair a stale generation with
    // the next dispatch's count
    std::atomic<uint64_t> dispatch{0};
    uint64_t generation = 0;
    std::atomic<uint64_t> done{0};
    std::atomic<PoolFn> fn{nullptr};
    void* ctx = nullptr;
    int num_workers = 1;
    static constexpr int DISPATCH_NW_BITS = 16;
    static int dispatch_nw(uint64_t d) { return (int) (d & ((1ull << DISPATCH_NW_BITS) - 1)); }
    std::vector<int> core_order;
    int pin_base = 0;       // first core_order entry the threads pin to (exl3_moe_cpu_pool_pin_siblings)

    // Workers at or above this index exit (see ensure); checked only while idle
    std::atomic<int> limit{0};
    std::atomic<int> live{0};
    // Windows Dekker handshake counter (workers currently parked in WaitOnAddress)
    std::atomic<int> sleeping{0};

    // Spin budget between jobs, and what the Linux pool adapts it by (check_contention)
    static constexpr int MAX_TRACKED = 256;
    static constexpr int DEFAULT_SPIN_US = 4000;
    struct alignas(64) PaddedCount { std::atomic<int64_t> v{0}; };
    bool adaptive_spin = true;
    int max_spin_us = DEFAULT_SPIN_US;
    std::atomic<int> spin_us{DEFAULT_SPIN_US};
    PaddedCount preempted[MAX_TRACKED];             // involuntary context switches, published by each worker
    int64_t window_count[MAX_TRACKED] = {};
    std::chrono::steady_clock::time_point window_start{};
    int quiet_windows = 4;

    Pool();
    void check_contention();
    void pin_self(int idx);
    void worker_loop(int idx, uint64_t seen);
    void ensure(int n);
    void prime();
    void run(PoolFn f, void* c, int n_req = 0);
};

extern Pool g_pool;
extern std::mutex g_pool_mutex;

} // namespace exl3_moe_cpu

#endif
