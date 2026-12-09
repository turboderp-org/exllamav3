#include <cuda_fp16.h>
#include "ngram.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <pybind11/pybind11.h>
#ifndef _WIN32
#include <unistd.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#endif
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <deque>
#include <string>
#include <thread>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include "util.h"
#include "util.cuh"

namespace py = pybind11;

/*

Embedding table fast path (Qwen3.8-Flash-Next PLE table, quantized token embeddings): the hot
loop stays on the CPU where the token ids already live (no device round trips), the scattered
table rows are gathered with threaded preads into a pinned staging buffer, and the trellis rows
are decoded by a memory-bound GPU kernel after one non-blocking H2D copy.

  ngram_hash_cpu:   eos-segmented n-gram hashing + global dedup: emits sorted unique table row
                    ids, the inverse map for the output gather, and each unique row's hash head.
                    Exact port of the torch reference (NGramEmbedding.compute_ngram_ids +
                    torch.unique), which the HF parity test pins down bitwise.
  ngram_gather_cpu: threaded pread of the unique rows (run-coalesced: unique ids are sorted, so
                    adjacent rows merge into single reads) into a caller buffer. This file holds
                    the Linux version; ngram_gather_win.cpp has the overlapped-ReadFile port.
  ngram_dequant:    one block per ring (an n-gram row, or one group of a token embedding row):
                    unpack the tail-biting ring bitstream, decode the mul1 codebook value per
                    element and apply the fp16 scale, then either add the per-head bias or
                    rotate the ring back and apply its sign vector. Matches dequant_rows() in
                    ngram_codec.py (fp16 codebook rounding included).

*/

#define MAX_RING_DIM 256
#define MUL1 0x83DCD12Du

int64_t ngram_hash_cpu
(
    const at::Tensor& ids,           // (bsz, ctx + seq) int64 CPU
    int64_t seq_len,
    const at::Tensor& multipliers,   // (ngram_size) int64 CPU
    const at::Tensor& offsets,       // (num_heads) int64 CPU
    const at::Tensor& sizes,         // (num_heads) int64 CPU
    int64_t heads_per_ngram,
    int64_t eos_token,
    at::Tensor uids,                 // (cap) int64 CPU out, cap >= bsz * seq * num_heads
    at::Tensor inverse,              // (bsz * seq * num_heads) int64 CPU out
    at::Tensor heads                 // (cap) int32 CPU out
)
{
    TORCH_CHECK(ids.device().is_cpu() && ids.dtype() == at::kLong && ids.is_contiguous(),
                "ngram_hash_cpu: ids must be contiguous int64 CPU");
    TORCH_CHECK(ids.dim() == 2, "ngram_hash_cpu: ids must be (bsz, ctx + seq)");
    // Host code reads and writes these through raw pointers
    for (const at::Tensor* t : std::initializer_list<const at::Tensor*> { &multipliers, &offsets, &sizes, &uids, &inverse })
        TORCH_CHECK(t->device().is_cpu() && t->dtype() == at::kLong && t->is_contiguous(),
                    "ngram_hash_cpu: multipliers, offsets, sizes, uids and inverse must be contiguous int64 CPU");
    TORCH_CHECK(heads.device().is_cpu() && heads.dtype() == at::kInt && heads.is_contiguous(),
                "ngram_hash_cpu: heads must be contiguous int32 CPU");
    int64_t bsz = ids.size(0);
    int64_t T = ids.size(1);
    int64_t ctx = T - seq_len;
    int64_t ngram_size = multipliers.numel();
    int64_t H = offsets.numel();
    TORCH_CHECK(seq_len >= 0 && ctx >= 0 && H == (ngram_size - 1) * heads_per_ngram, "ngram_hash_cpu: dims");
    TORCH_CHECK(sizes.numel() == H, "ngram_hash_cpu: sizes must have one entry per head");
    int64_t n = bsz * seq_len * H;
    TORCH_CHECK(uids.numel() >= n && inverse.numel() >= n && heads.numel() >= n,
                "ngram_hash_cpu: output buffers too small");

    const int64_t* idp = (const int64_t*) ids.data_ptr();
    const int64_t* mult = (const int64_t*) multipliers.data_ptr();
    const int64_t* offs = (const int64_t*) offsets.data_ptr();
    const int64_t* szs = (const int64_t*) sizes.data_ptr();
    int64_t* uids_p = (int64_t*) uids.data_ptr();
    int64_t* inv_p = (int64_t*) inverse.data_ptr();
    int32_t* heads_p = (int32_t*) heads.data_ptr();
    for (int64_t h = 0; h < H; ++h)
        TORCH_CHECK(szs[h] > 0, "ngram_hash_cpu: empty hash table for head ", h);
    if (!n) return 0;

    py::gil_scoped_release release;

    // Decode fast path: single position (bsz == 1, seq_len == 1) with strictly ascending,
    // disjoint per-head ranges. Every head lands in its own disjoint range in ascending order,
    // so uids are already sorted & unique (U == H), inverse[h] == h, and heads[h] == h — no
    // heap allocation, sort, or upper_bound needed.
    if (bsz == 1 && seq_len == 1)
    {
        bool disjoint = true;
        for (int64_t h = 1; h < H; ++h)
        {
            if (offs[h - 1] + szs[h - 1] > offs[h])
            {
                disjoint = false;
                break;
            }
        }
        if (disjoint)
        {
            const int64_t p = ctx;
            int64_t prev_eos = -1;
            const int64_t scan_lo = std::max<int64_t>(0, p - (ngram_size - 1));
            for (int64_t q = p - 1; q >= scan_lo; --q)
            {
                if (idp[q] == eos_token)
                {
                    prev_eos = q;
                    break;
                }
            }
            const int64_t seg_start = prev_eos + 1;
            uint64_t mixed = (uint64_t) idp[p] * (uint64_t) mult[0];
            for (int64_t s = 1; s < ngram_size; ++s)
            {
                int64_t src = (p - s >= seg_start && p - s >= 0) ? idp[p - s] : eos_token;
                mixed ^= (uint64_t) src * (uint64_t) mult[s];
                int64_t lo = (s - 1) * heads_per_ngram;
                for (int64_t h = lo; h < lo + heads_per_ngram; ++h)
                {
                    int64_t m = (int64_t) mixed % szs[h];
                    if (m < 0) m += szs[h];
                    uids_p[h] = m + offs[h];
                    inv_p[h] = h;
                    heads_p[h] = (int32_t) h;
                }
            }
            return H;
        }
    }

    struct HK { int64_t hash; int64_t idx; };
    std::vector<HK> hk((size_t) n);

    for (int64_t b = 0; b < bsz; ++b)
    {
        const int64_t* row = idp + b * T;
        int64_t prev_eos = -1;   // last eos position strictly before p
        for (int64_t p = 0; p < T; ++p)
        {
            if (p > 0 && row[p - 1] == eos_token) prev_eos = p - 1;
            if (p >= ctx)
            {
                int64_t seg_start = prev_eos + 1;
                uint64_t mixed = (uint64_t) row[p] * (uint64_t) mult[0];
                int64_t* out = inv_p + (b * seq_len + (p - ctx)) * H;
                for (int64_t s = 1; s < ngram_size; ++s)
                {
                    int64_t src = (p - s >= seg_start && p - s >= 0) ? row[p - s] : eos_token;
                    mixed ^= (uint64_t) src * (uint64_t) mult[s];
                    int64_t lo = (s - 1) * heads_per_ngram;
                    for (int64_t h = lo; h < lo + heads_per_ngram; ++h)
                    {
                        int64_t m = (int64_t) mixed % szs[h];
                        if (m < 0) m += szs[h];
                        int64_t idx = (b * seq_len + (p - ctx)) * H + h;
                        hk[(size_t) idx] = { m + offs[h], idx };
                        (void) out;
                    }
                }
            }
        }
    }

    std::sort(hk.begin(), hk.end(), [](const HK& a, const HK& b) { return a.hash < b.hash; });

    int64_t u = -1;
    int64_t last = -1;
    for (int64_t i = 0; i < n; ++i)
    {
        if (u < 0 || hk[(size_t) i].hash != last)
        {
            last = hk[(size_t) i].hash;
            uids_p[++u] = last;
            // hash head: the offsets are ascending starts of disjoint per-head ranges
            int64_t h = (int64_t) (std::upper_bound(offs, offs + H, last) - offs) - 1;
            heads_p[u] = (int32_t) h;
        }
        inv_p[hk[(size_t) i].idx] = u;
    }
    return u + 1;
}

// Persistent gather pool. Decode-time gathers are a handful of scattered rows whose COLD
// latency dominates: they must all be in flight concurrently (a sequential loop pays one full
// disk latency per row -- measured 16 x ~78us = 1.25ms/token cold). Spawning threads per call
// would cost more than the reads, so lazily started workers pull (offset, dst, bytes) tasks
// from a queue: one task per coalesced run for small gathers, chunked run groups for prefill-
// sized ones. The pool object is intentionally leaked (never destructed) -- joining or
// destroying a static condvar at process exit deadlocks (see the stloader shutdown notes).

#ifndef _WIN32

namespace
{

static std::atomic<bool>& ngram_explicit_ram_budget_flag()
{
    static std::atomic<bool> flag { []() {
        const char* e = std::getenv("EXL3_MOE_RAM_BUDGET_MB");
        if (!e || !e[0]) return false;
        return std::atoi(e) > 0;
    }() };
    return flag;
}

static int parse_dontneed_mode(const char* e)
{
    if (!e || !e[0]) return 3;   // default: auto
    std::string s(e);
    for (char& ch : s)
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "0" || s == "off" || s == "false") return 0;
    if (s == "1" || s == "all" || s == "always") return 1;
    if (s == "2" || s == "prefill") return 2;
    if (s == "auto") return 3;
    return 3;
}

static inline bool eval_dontneed_mode(
    int64_t U,
    int mode,
    int64_t mem_avail_mb,
    int64_t min_free_mb,
    bool explicit_mcr
)
{
    if (mode == 0) return false;
    if (mode == 1) return true;
    if (U < 512) return false;
    if (mode == 2) return true;
    if (explicit_mcr) return true;
    return mem_avail_mb >= 0 && mem_avail_mb < min_free_mb;
}

static int64_t linux_mem_available_mb()
{
    static std::mutex mx;
    static int64_t cached_mb = -1;
    static auto last_read = std::chrono::steady_clock::time_point::min();

    std::lock_guard<std::mutex> lk(mx);
    const auto now = std::chrono::steady_clock::now();
    if (last_read != std::chrono::steady_clock::time_point::min() &&
        (now - last_read) < std::chrono::milliseconds(1000))
    {
        return cached_mb;
    }
    last_read = now;

    int fd = ::open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0)
    {
        cached_mb = -1;
        return cached_mb;
    }
    char buf[2048];
    ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0)
    {
        cached_mb = -1;
        return cached_mb;
    }
    buf[n] = '\0';

    const char* p = std::strstr(buf, "MemAvailable:");
    if (!p)
    {
        cached_mb = -1;
        return cached_mb;
    }
    p += 13;
    while (*p == ' ' || *p == '\t') ++p;
    char* endp = nullptr;
    long long kb = std::strtoll(p, &endp, 10);
    if (endp == p || kb < 0)
    {
        cached_mb = -1;
        return cached_mb;
    }
    cached_mb = static_cast<int64_t>(kb / 1024);
    return cached_mb;
}

// Gathers of up to this many runs try the page cache on the calling thread first
constexpr size_t GATHER_INLINE_MAX_RUNS = 64;

// Reads a cold gather keeps in flight
constexpr int GATHER_POOL_THREADS = 128;

// Linux-only read-only mmap cache for safetensors row tables: maps the same OS page cache
// that pread populates (zero extra anonymous RAM), turning warm prefill gathers of 100k+ tiny
// rows from hundreds of thousands of pread syscalls into direct user-space memcpy while
// MADV_RANDOM avoids wasteful kernel readahead on cold faults. Keyed by fd and validated
// against (st_dev, st_ino, st_size) on every lookup; shared_ptr keeps mappings alive across
// any in-flight GatherJob if an fd is closed and reused. EXL3_NGRAM_MMAP=0 disables.
struct MmapRegion
{
    const uint8_t* base = nullptr;
    size_t size = 0;
    dev_t dev = 0;
    ino_t ino = 0;
    ~MmapRegion()
    {
        if (base) munmap(const_cast<uint8_t*>(base), size);
    }
};

struct MmapCache
{
    std::mutex mx;
    std::unordered_map<int, std::shared_ptr<MmapRegion>> by_fd;

    std::shared_ptr<MmapRegion> get(int fd)
    {
        static bool enabled = []() {
            const char* e = std::getenv("EXL3_NGRAM_MMAP");
            return !e || e[0] != '0';
        }();
        if (!enabled) return nullptr;

        struct stat st {};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0)
            return nullptr;
        const size_t fsz = (size_t) st.st_size;

        {
            std::lock_guard<std::mutex> lk(mx);
            auto it = by_fd.find(fd);
            if (it != by_fd.end())
            {
                auto& r = it->second;
                if (r && r->dev == st.st_dev && r->ino == st.st_ino && r->size == fsz)
                    return r;
            }
        }

        void* p = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) return nullptr;
        madvise(p, fsz, MADV_RANDOM);

        auto reg = std::make_shared<MmapRegion>();
        reg->base = (const uint8_t*) p;
        reg->size = fsz;
        reg->dev = st.st_dev;
        reg->ino = st.st_ino;

        std::lock_guard<std::mutex> lk(mx);
        auto& slot = by_fd[fd];
        if (slot && slot->dev == st.st_dev && slot->ino == st.st_ino && slot->size == fsz)
            return slot;
        slot = reg;
        return reg;
    }

    void drop(int fd)
    {
        std::lock_guard<std::mutex> lk(mx);
        by_fd.erase(fd);
    }
};

MmapCache* mmap_cache()
{
    static MmapCache* cache = new MmapCache();   // leaked: outlives detached GatherPool threads
    return cache;
}

static int available_cpus()
{
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0)
    {
        int n = CPU_COUNT(&set);
        if (n > 0) return n;
    }
    return 4;
}

// Probe a handful of evenly spaced runs with RWF_NOWAIT to tell whether a large prefill
// gather is already warm in the OS page cache (so we don't wake 128 threads onto 1-2 host LPs)
static bool probe_runs_warm(
    int fd,
    int64_t base_offset,
    int64_t row_bytes,
    int64_t uid_base,
    const int64_t* up,
    const std::vector<std::pair<int64_t, int64_t>>& runs
)
{
#ifdef RWF_NOWAIT
    constexpr size_t PROBE_N = 8;
    size_t n_runs = runs.size();
    if (!n_runs) return true;
    uint8_t probe_byte = 0;
    struct iovec iov { &probe_byte, 1 };
    size_t step = std::max<size_t>(1, n_runs / PROBE_N);
    for (size_t r = 0, tested = 0; r < n_runs && tested < PROBE_N; r += step, ++tested)
    {
        int64_t off = base_offset + (up[runs[r].first] - uid_base) * row_bytes;
        ssize_t got = preadv2(fd, &iov, 1, (off_t) off, RWF_NOWAIT);
        if (got != 1) return false;
    }
    return true;
#else
    return false;
#endif
}

// Page-cache eviction mode for Linux disk-streamed tables:
//   "auto" (default): evict large prefill gathers (U >= 512) only when MemAvailable < 4096 MiB
//       (EXL3_NGRAM_DONTNEED_MIN_FREE_MB) or an explicit numeric -mcr RAM budget is active
//   "2" / "prefill": evict all large prefill-sized gathers (U >= 512) unconditionally
//   "1": evict read pages after every gather
//   "0": disable fadvise eviction
static inline bool gather_dontneed_for_rows(int64_t U)
{
    static const int mode = parse_dontneed_mode(std::getenv("EXL3_NGRAM_DONTNEED"));
    static const int64_t min_free_mb = []() {
        const char* e = std::getenv("EXL3_NGRAM_DONTNEED_MIN_FREE_MB");
        if (!e || !e[0]) return int64_t(4096);
        long long v = std::strtoll(e, nullptr, 10);
        return v > 0 ? static_cast<int64_t>(v) : int64_t(0);
    }();
    if (mode == 0) return false;
    if (mode == 1) return true;
    if (U < 512) return false;
    if (mode == 2) return true;
    if (ngram_explicit_ram_budget_flag().load(std::memory_order_relaxed))
        return true;
    return eval_dontneed_mode(U, mode, linux_mem_available_mb(), min_free_mb, false);
}

struct GatherJob
{
    int fd;
    int64_t base_offset;
    int64_t row_bytes;
    int64_t uid_base;
    bool dontneed = false;
    const int64_t* up;
    uint8_t* op;
    std::shared_ptr<MmapRegion> mmap_reg;
    const uint8_t* mmap_base = nullptr;
    std::vector<int64_t> uids_owned;
    std::vector<std::pair<int64_t, int64_t>> tasks;   // uid-index spans [i0, i1)
    size_t next = 0;                                  // guarded by GatherPool::mx
    size_t pending = 0;                               // guarded by done_mx
    std::atomic<bool> failed { false };
    std::mutex done_mx;
    std::condition_variable done_cv;
};

struct GatherPool
{
    std::mutex mx;
    std::condition_variable cv_work;
    std::deque<GatherJob*> jobs;
    bool started = false;

    static void read_span(GatherJob* c, int64_t i0, int64_t i1)
    {
        if (c->mmap_base)
        {
            int64_t i = i0;
            while (i < i1)
            {
                int64_t j = i + 1;
                while (j < i1 && c->up[j] == c->up[j - 1] + 1) ++j;
                int64_t off = c->base_offset + (c->up[i] - c->uid_base) * c->row_bytes;
                int64_t nbytes = (j - i) * c->row_bytes;
                std::memcpy(c->op + i * c->row_bytes, c->mmap_base + off, (size_t) nbytes);
                i = j;
            }
            return;
        }
        int64_t i = i0;
        while (i < i1)
        {
            // coalesce a run of consecutive rows into one read
            int64_t j = i + 1;
            while (j < i1 && c->up[j] == c->up[j - 1] + 1) ++j;
            int64_t off = c->base_offset + (c->up[i] - c->uid_base) * c->row_bytes;
            int64_t nbytes = (j - i) * c->row_bytes;
            int64_t pos = 0;
            while (pos < nbytes)
            {
                ssize_t got = pread(c->fd, c->op + i * c->row_bytes + pos,
                                    (size_t) (nbytes - pos), (off_t) (off + pos));
                if (got <= 0) { c->failed.store(true); return; }
                pos += got;
            }
            if (c->dontneed && nbytes > 0)
            {
                const int64_t ps = 4096;
                int64_t a0 = off & ~(ps - 1);
                int64_t a1 = (off + nbytes + ps - 1) & ~(ps - 1);
                if (a1 > a0)
                    posix_fadvise(c->fd, (off_t) a0, (off_t) (a1 - a0), POSIX_FADV_DONTNEED);
            }
            i = j;
        }
    }

    void worker()
    {
        std::unique_lock<std::mutex> lk(mx);
        while (true)
        {
            cv_work.wait(lk, [&] { return !jobs.empty(); });
            GatherJob* job = jobs.front();
            size_t idx = job->next++;
            auto span = job->tasks[idx];
            if (job->next >= job->tasks.size())
                jobs.pop_front();
            lk.unlock();
            read_span(job, span.first, span.second);
            {
                std::lock_guard<std::mutex> dlk(job->done_mx);
                if (--job->pending == 0)
                    job->done_cv.notify_all();
            }
            lk.lock();
        }
    }

    void submit(GatherJob* job, size_t max_workers = (size_t) GATHER_POOL_THREADS)
    {
        std::unique_lock<std::mutex> lk(mx);
        if (!started)
        {
            started = true;
            // The workers wait on the device, not the CPU: their number is the queue depth of a cold
            // gather, and NVMe arrays keep scaling well past one read in flight per core
            for (int i = 0; i < GATHER_POOL_THREADS; ++i)
                std::thread(&GatherPool::worker, this).detach();
        }
        job->next = 0;
        job->pending = job->tasks.size();
        size_t n_wake = std::min(job->tasks.size(), std::max<size_t>(1, max_workers));
        jobs.push_back(job);
        // Wake only as many workers as needed for this gather's concurrency
        if (n_wake < (size_t) GATHER_POOL_THREADS)
            for (size_t i = 0; i < n_wake; ++i) cv_work.notify_one();
        else
            cv_work.notify_all();
    }

    void drain_and_wait(GatherJob* job)
    {
        // The caller drains any unclaimed tasks too: page-cache-warm gathers (~us per read) then
        // finish in-line instead of stalling ~100us on worker wake/sleep latency, while cold
        // gathers still fan out across whichever workers wake in time
        while (true)
        {
            std::pair<int64_t, int64_t> span;
            {
                std::lock_guard<std::mutex> lk(mx);
                if (job->next >= job->tasks.size()) break;
                size_t idx = job->next++;
                span = job->tasks[idx];
                if (job->next >= job->tasks.size())
                {
                    auto it = std::find(jobs.begin(), jobs.end(), job);
                    if (it != jobs.end()) jobs.erase(it);
                }
            }
            read_span(job, span.first, span.second);
            {
                std::lock_guard<std::mutex> dlk(job->done_mx);
                if (--job->pending == 0)
                    job->done_cv.notify_all();
            }
        }
        std::unique_lock<std::mutex> dlk(job->done_mx);
        job->done_cv.wait(dlk, [&] { return job->pending == 0; });
    }

    void run(GatherJob* job, size_t max_workers = (size_t) GATHER_POOL_THREADS)
    {
        submit(job, max_workers);
        drain_and_wait(job);
    }
};

GatherPool* gather_pool()
{
    static GatherPool* pool = new GatherPool();   // leaked: see note above
    return pool;
}

static void build_tasks(
    const std::vector<std::pair<int64_t, int64_t>>& runs,
    std::vector<std::pair<int64_t, int64_t>>& tasks,
    size_t max_tasks = 4 * (size_t) GATHER_POOL_THREADS
)
{
    // One span task per run keeps every cold read in flight at once; past a few tasks per worker,
    // group whole runs into span tasks so the queue overhead stays negligible (a worker issues its
    // group's runs sequentially -- pool-width reads still in flight)
    size_t n_runs = runs.size();
    size_t group = (n_runs + max_tasks - 1) / max_tasks;
    tasks.reserve((n_runs + group - 1) / group);
    for (size_t r = 0; r < n_runs; r += group)
    {
        size_t r1 = std::min(n_runs, r + group);
        tasks.emplace_back(runs[r].first, runs[r1 - 1].first + runs[r1 - 1].second);
    }
}

static size_t prepare_large_gather(
    GatherJob* job,
    const std::vector<std::pair<int64_t, int64_t>>& runs,
    int64_t U
)
{
    size_t max_tasks = 4 * (size_t) GATHER_POOL_THREADS;
    size_t max_workers = (size_t) GATHER_POOL_THREADS;
    if (runs.size() > GATHER_INLINE_MAX_RUNS)
    {
        if (job->dontneed)
        {
            // Drop any private mmap before pread + POSIX_FADV_DONTNEED so PTEs don't pin clean pages
            mmap_cache()->drop(job->fd);
        }
        else
        {
            auto reg = mmap_cache()->get(job->fd);
            if (reg)
            {
                int64_t min_off = job->base_offset + (job->up[0] - job->uid_base) * job->row_bytes;
                int64_t max_end = job->base_offset + (job->up[U - 1] - job->uid_base + 1) * job->row_bytes;
                if (min_off >= 0 && max_end <= (int64_t) reg->size)
                {
                    job->mmap_reg = std::move(reg);
                    job->mmap_base = job->mmap_reg->base;
                }
            }
        }
        if (probe_runs_warm(job->fd, job->base_offset, job->row_bytes, job->uid_base, job->up, runs))
        {
            int cpus = available_cpus();
            max_workers = (size_t) std::max(1, std::min(cpus, 8));
            max_tasks = std::max<size_t>(2, max_workers * 2);
        }
    }
    build_tasks(runs, job->tasks, max_tasks);
    return max_workers;
}

}  // namespace

void ngram_gather_cpu
(
    int64_t fd,
    int64_t base_offset,
    int64_t row_bytes,
    const at::Tensor& uids,          // (U) int64 CPU, sorted ascending
    int64_t uid_base,                // subtracted from uids (shard-local row index)
    at::Tensor out                   // (U, row_bytes / itemsize) CPU, contiguous
)
{
    TORCH_CHECK(uids.device().is_cpu() && uids.dtype() == at::kLong && uids.is_contiguous(),
                "ngram_gather_cpu: uids must be contiguous int64 CPU");
    TORCH_CHECK(out.device().is_cpu() && out.is_contiguous(), "ngram_gather_cpu: bad out");
    int64_t U = uids.numel();
    TORCH_CHECK(out.size(0) >= U && out.size(1) * out.element_size() == row_bytes,
                "ngram_gather_cpu: out shape");
    if (!U || !row_bytes) return;
    const int64_t* up = (const int64_t*) uids.data_ptr();
    uint8_t* op = (uint8_t*) out.data_ptr();

    py::gil_scoped_release release;

    GatherJob job;
    job.fd = (int) fd;
    job.base_offset = base_offset;
    job.row_bytes = row_bytes;
    job.uid_base = uid_base;
    job.dontneed = gather_dontneed_for_rows(U);
    job.up = up;
    job.op = op;

    // Coalesce consecutive rows into runs
    std::vector<std::pair<int64_t, int64_t>> runs;   // (first index, count)
    runs.reserve(64);
    for (int64_t i = 0; i < U; )
    {
        int64_t j = i + 1;
        while (j < U && up[j] == up[j - 1] + 1) ++j;
        runs.emplace_back(i, j - i);
        i = j;
    }
    size_t n_runs = runs.size();

    if (n_runs == 1)
    {
        // single contiguous read: no pool round trip
        GatherPool::read_span(&job, 0, U);
        TORCH_CHECK(!job.failed.load(), "ngram_gather_cpu: short read");
        return;
    }

    #ifdef RWF_NOWAIT
    // Decode-sized gathers: rows that are in the page cache are read on this thread, where waking the
    // pool would cost more than the reads themselves. RWF_NOWAIT makes a read that would have to wait
    // for the device return at once instead, and the runs it leaves go to the pool as before
    if (n_runs <= GATHER_INLINE_MAX_RUNS)
    {
        size_t left = 0;
        for (size_t r = 0; r < n_runs; ++r)
        {
            int64_t i = runs[r].first;
            int64_t nbytes = runs[r].second * row_bytes;
            struct iovec iov { op + i * row_bytes, (size_t) nbytes };
            ssize_t got = preadv2((int) fd, &iov, 1, (off_t) (base_offset + (up[i] - uid_base) * row_bytes), RWF_NOWAIT);
            if (got != (ssize_t) nbytes)
                runs[left++] = runs[r];
        }
        if (!left) return;
        runs.resize(left);
    }
    #endif

    size_t max_workers = prepare_large_gather(&job, runs, U);
    gather_pool()->run(&job, max_workers);
    TORCH_CHECK(!job.failed.load(), "ngram_gather_cpu: short read");
}

int64_t ngram_gather_start_cpu
(
    int64_t fd,
    int64_t base_offset,
    int64_t row_bytes,
    const at::Tensor& uids,          // (U) int64 CPU, sorted ascending
    int64_t uid_base,                // subtracted from uids (shard-local row index)
    int64_t num_rows,                // valid shard row count [uid_base, uid_base + num_rows)
    at::Tensor out                   // (U, row_bytes / itemsize) CPU, contiguous
)
{
    TORCH_CHECK(uids.device().is_cpu() && uids.dtype() == at::kLong && uids.is_contiguous(),
                "ngram_gather_start_cpu: uids must be contiguous int64 CPU");
    TORCH_CHECK(out.device().is_cpu() && out.is_contiguous(), "ngram_gather_start_cpu: bad out");
    int64_t U = uids.numel();
    TORCH_CHECK(out.size(0) >= U && out.size(1) * out.element_size() == row_bytes,
                "ngram_gather_start_cpu: out shape");
    if (!U || !row_bytes) return 0;
    const int64_t* up = (const int64_t*) uids.data_ptr();
    uint8_t* op = (uint8_t*) out.data_ptr();

    // Bounds check in C++ (avoids Python torch.aminmax dispatch per forward)
    const int64_t uid_end = uid_base + num_rows;
    for (int64_t i = 0; i < U; ++i)
    {
        TORCH_CHECK_INDEX(up[i] >= uid_base && up[i] < uid_end,
                          "ngram_gather_start_cpu: row index out of range");
    }

    py::gil_scoped_release release;

    std::vector<std::pair<int64_t, int64_t>> runs;
    runs.reserve(64);
    for (int64_t i = 0; i < U; )
    {
        int64_t j = i + 1;
        while (j < U && up[j] == up[j - 1] + 1) ++j;
        runs.emplace_back(i, j - i);
        i = j;
    }
    size_t n_runs = runs.size();

    #ifdef RWF_NOWAIT
    if (n_runs <= GATHER_INLINE_MAX_RUNS)
    {
        size_t left = 0;
        for (size_t r = 0; r < n_runs; ++r)
        {
            int64_t i = runs[r].first;
            int64_t nbytes = runs[r].second * row_bytes;
            struct iovec iov { op + i * row_bytes, (size_t) nbytes };
            ssize_t got = preadv2((int) fd, &iov, 1, (off_t) (base_offset + (up[i] - uid_base) * row_bytes), RWF_NOWAIT);
            if (got != (ssize_t) nbytes)
                runs[left++] = runs[r];
        }
        if (!left) return 0;   // all rows were page-cache warm and completed inline
        runs.resize(left);
    }
    #endif

    auto* job = new GatherJob();
    job->fd = (int) fd;
    job->base_offset = base_offset;
    job->row_bytes = row_bytes;
    job->uid_base = uid_base;
    job->dontneed = gather_dontneed_for_rows(U);
    job->uids_owned.assign(up, up + U);
    job->up = job->uids_owned.data();
    job->op = op;
    size_t max_workers = prepare_large_gather(job, runs, U);
    gather_pool()->submit(job, max_workers);
    return (int64_t) (uintptr_t) job;
}

void ngram_gather_wait_cpu(int64_t handle)
{
    if (!handle) return;
    auto* job = (GatherJob*) (uintptr_t) handle;
    bool failed = false;
    {
        py::gil_scoped_release release;
        gather_pool()->drain_and_wait(job);
        failed = job->failed.load();
        delete job;
    }
    TORCH_CHECK(!failed, "ngram_gather_wait_cpu: short read");
}

void ngram_set_explicit_ram_budget(bool active)
{
    ngram_explicit_ram_budget_flag().store(active, std::memory_order_relaxed);
}

bool ngram_gather_dontneed_for_rows(int64_t U)
{
    return gather_dontneed_for_rows(U);
}

bool ngram_eval_dontneed(int64_t U, const std::string& mode_str, int64_t mem_avail_mb, int64_t min_free_mb, bool explicit_mcr)
{
    return eval_dontneed_mode(U, parse_dontneed_mode(mode_str.c_str()), mem_avail_mb, min_free_mb, explicit_mcr);
}

#else

void ngram_set_explicit_ram_budget(bool) {}
bool ngram_gather_dontneed_for_rows(int64_t) { return false; }
bool ngram_eval_dontneed(int64_t, const std::string&, int64_t, int64_t, bool) { return false; }

#endif  // ^ Linux (pread); the Windows version (overlapped ReadFile) is in ngram_gather_win.cpp

__global__ __launch_bounds__(MAX_RING_DIM)
void ngram_dequant_kernel
(
    const int16_t* __restrict__ packed,   // (U, 1 + dim * K / 16)
    const int32_t* __restrict__ heads,    // (U) row of aux per ring, or null for ring index mod num_heads
    const half* __restrict__ aux,         // (num_heads, dim) bias, or signs when rotating; may be null
    half* __restrict__ out,               // (U, dim)
    const int K,
    const int words,                      // 1 + dim * K / 16
    const int num_heads,
    const bool rotate
)
{
    const int r = blockIdx.x;
    const int i = threadIdx.x;
    const int dim = blockDim.x;

    extern __shared__ float sf[];
    uint16_t* sw = (uint16_t*) (sf + dim);
    if (i < words) sw[i] = (uint16_t) packed[(size_t) r * words + i];
    __syncthreads();

    float scale = __half2float(__ushort_as_half(sw[0]));

    // stream bit m of element i lives at ring position ((i - m / K) mod dim) * K + m % K
    uint32_t state = 0;
    #pragma unroll 4
    for (int m = 0; m < 16; ++m)
    {
        int pos = i - m / K;
        if (pos < 0) pos += dim;
        int sb = pos * K + m % K;
        uint32_t bit = (sw[1 + (sb >> 4)] >> (sb & 15)) & 1;
        state |= bit << m;
    }

    // mul1 codebook value, rounded to fp16 like the cached table
    uint32_t prod = state * MUL1;
    float h = 1024.0f + (float) ((prod & 0xff) + ((prod >> 8) & 0xff) +
                                 ((prod >> 16) & 0xff) + ((prod >> 24) & 0xff));
    float k_inv = __half2float(__ushort_as_half(0x1eee));
    float k_bias = __half2float(__ushort_as_half(0xc931));
    float v = __half2float(__float2half_rn(h * k_inv + k_bias)) * scale;

    float a = 0.0f;
    if (aux)
    {
        // The loader validates the bias row count against the head count; the bound here keeps a
        // bad head id from reading outside aux regardless (issue #525)
        int head = heads ? heads[r] : r % num_heads;
        head = max(0, min(head, num_heads - 1));
        a = __half2float(aux[(size_t) head * dim + i]);
    }

    if (rotate)
    {
        // Walsh-Hadamard transform across the block, one butterfly stage per bit of the index
        sf[i] = v;
        __syncthreads();
        for (int s = 1; s < dim; s <<= 1)
        {
            float lo = sf[i & ~s];
            float hi = sf[i | s];
            __syncthreads();
            sf[i] = (i & s) ? lo - hi : lo + hi;
            __syncthreads();
        }
        v = sf[i] * (1.0f / sqrtf((float) dim));
        if (aux) v *= a;
    }
    else v += a;

    out[(size_t) r * dim + i] = __float2half_rn(v);
}

void ngram_dequant
(
    const at::Tensor& packed,                   // (U, 1 + dim * K / 16) int16 CUDA
    int64_t K,
    const c10::optional<at::Tensor>& heads,     // (U) int32 CUDA
    const c10::optional<at::Tensor>& aux,       // (num_heads, dim) half CUDA
    at::Tensor out,                             // (U, dim) half CUDA
    bool rotate
)
{
    const at::cuda::OptionalCUDAGuard device_guard(packed.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(packed, kShort);
    TORCH_CHECK_DTYPE(out, kHalf);
    TORCH_CHECK(packed.is_contiguous() && out.is_contiguous(), "ngram_dequant: contiguous inputs required");
    int64_t U = packed.size(0);
    int words = (int) packed.size(1);
    int dim = (int) out.size(1);
    TORCH_CHECK(1 <= K && K <= 8 && words == 1 + dim * (int) K / 16, "ngram_dequant: bad K/words");
    TORCH_CHECK(dim <= MAX_RING_DIM && dim % 16 == 0 && out.size(0) >= U, "ngram_dequant: shapes");
    TORCH_CHECK(!rotate || (dim & (dim - 1)) == 0, "ngram_dequant: rotation needs a power of two");
    if (heads)
    {
        TORCH_CHECK_DTYPE((*heads), kInt);
        TORCH_CHECK(aux && heads->is_contiguous() && heads->numel() >= U, "ngram_dequant: heads");
    }
    if (aux)
    {
        TORCH_CHECK_DTYPE((*aux), kHalf);
        TORCH_CHECK(aux->is_contiguous() && aux->dim() == 2 && aux->size(1) == dim, "ngram_dequant: aux shape");
        TORCH_CHECK(!U || aux->size(0) > 0, "ngram_dequant: aux is empty");
    }
    if (!U || !dim) return;

    size_t smem = dim * sizeof(float) + ((words + 1) & ~1) * sizeof(uint16_t);
    ngram_dequant_kernel<<<(unsigned int) U, dim, smem, stream>>>
    (
        (const int16_t*) packed.data_ptr(),
        heads ? (const int32_t*) heads->data_ptr() : nullptr,
        aux ? (const half*) aux->data_ptr() : nullptr,
        (half*) out.data_ptr(),
        (int) K,
        words,
        aux ? (int) aux->size(0) : 1,
        rotate
    );
    cuda_check(cudaPeekAtLastError());
}
