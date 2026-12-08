#include <cuda_fp16.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include "coop_autotune.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <numeric>
#include <vector>

#include "../util.cuh"
#include "../util.h"

//#define CACHEDEBUG 1

namespace
{

constexpr uint64_t COOP_AUTOTUNE_VERSION = 7;
constexpr char DISK_CACHE_MAGIC[8] = { 'E', 'X', '3', 'A', 'T', 'U', 'N', 'E' };
constexpr uint32_t DISK_CACHE_FORMAT = 1;

struct ExpandedCandidate
{
    void* kernel;
    int block_dim;
    int num_sms;
    int concurrency;
    int tag;
    float latency;
    std::vector<float> samples;
};

struct DiskCacheHeader
{
    char magic[8];
    uint32_t format;
    uint32_t record_size;
};

struct DiskCacheRecordV1
{
    uint64_t hash;
    int32_t tag;
    int32_t block_dim;
    int32_t num_sms;
    int32_t concurrency;
    uint32_t reserved0;
    uint32_t reserved1;
};

std::map<uint64_t, CoopAutotuneLaunch> launch_cache;

// Largest MaxDynamicSharedMemorySize set so far, per (device, kernel)
std::map<std::pair<int, void*>, size_t> smem_limit;

std::mutex disk_mutex;
bool disk_cache_loaded = false;
std::map<uint64_t, DiskCacheRecordV1> disk_cache;

// EXL3_DEBUG_AUTOTUNE: print every probe/measurement launch and synchronize after it, so a launch that
// never completes (a grid-barrier kernel past true co-residency) is named instead of hanging silently
static bool debug_autotune()
{
    static const bool v = std::getenv("EXL3_DEBUG_AUTOTUNE") != nullptr;
    return v;
}

uint64_t salt_hash(uint64_t hash)
{
    hash ^= COOP_AUTOTUNE_VERSION;
    hash *= 1099511628211ull;
    return hash;
}

std::filesystem::path disk_cache_path()
{
    const char* override_path = std::getenv("EXLLAMAV3_TUNE_CACHE");
    if (override_path && override_path[0])
    {
        std::filesystem::path path = std::filesystem::path(override_path);
        std::error_code ec;
        if (std::filesystem::is_directory(path, ec))
            return path / "coop_autotune_v1.bin";
        return path;
    }

    std::filesystem::path base;
    #ifdef _WIN32
    const char* local_app_data = std::getenv("LOCALAPPDATA");
    if (local_app_data && local_app_data[0])
        base = std::filesystem::path(local_app_data);
    else
    {
        const char* user_profile = std::getenv("USERPROFILE");
        if (!user_profile || !user_profile[0]) return {};
        std::filesystem::path user_path = std::filesystem::path(user_profile);
        std::filesystem::path local_path = user_path / "AppData" / "Local";
        std::error_code ec;
        if (std::filesystem::exists(local_path, ec))
            base = local_path;
        else
            base = user_path;
    }

    return base / "exllamav3" / "autotune" / "coop_autotune_v1.bin";
    #else
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    if (xdg && xdg[0])
        base = std::filesystem::path(xdg);
    else
    {
        const char* home = std::getenv("HOME");
        if (!home || !home[0]) return {};
        base = std::filesystem::path(home) / ".cache";
    }

    return base / "exllamav3" / "autotune" / "coop_autotune_v1.bin";
    #endif
}

bool read_disk_header(std::ifstream& in)
{
    DiskCacheHeader header;
    in.read((char*) &header, sizeof(header));
    if (!in) return false;
    if (std::memcmp(header.magic, DISK_CACHE_MAGIC, sizeof(header.magic)) != 0) return false;
    if (header.format != DISK_CACHE_FORMAT) return false;
    if (header.record_size < sizeof(DiskCacheRecordV1)) return false;
    return true;
}

void load_disk_cache_locked()
{
    if (disk_cache_loaded) return;
    disk_cache_loaded = true;

    std::filesystem::path path = disk_cache_path();
    if (path.empty() || !std::filesystem::exists(path)) return;

    std::ifstream in(path, std::ios::binary);
    if (!in || !read_disk_header(in)) return;

    DiskCacheHeader header;
    in.seekg(0, std::ios::beg);
    in.read((char*) &header, sizeof(header));
    if (!in) return;

    std::vector<char> record_bytes(header.record_size);
    while (in.read(record_bytes.data(), header.record_size))
    {
        // An embedded header (two processes appended their first record concurrently): rewind to
        // just after it and keep reading records from there
        if (header.record_size >= sizeof(DiskCacheHeader) &&
            std::memcmp(record_bytes.data(), DISK_CACHE_MAGIC, sizeof(DISK_CACHE_MAGIC)) == 0)
        {
            in.seekg(-(std::streamoff)(header.record_size - sizeof(DiskCacheHeader)), std::ios::cur);
            continue;
        }
        DiskCacheRecordV1 record;
        std::memcpy(&record, record_bytes.data(), sizeof(record));
        disk_cache[record.hash] = record;
    }

    #ifdef CACHEDEBUG
    printf
    (
        "coop_autotune cache loaded: path=%s records=%zu\n",
        path.string().c_str(),
        disk_cache.size()
    );
    #endif
}

void append_disk_cache_locked(const DiskCacheRecordV1& record)
{
    std::filesystem::path path = disk_cache_path();
    if (path.empty()) return;

    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) return;

    bool write_header = !std::filesystem::exists(path) || std::filesystem::file_size(path, ec) == 0;
    std::ofstream out(path, std::ios::binary | std::ios::app);
    if (!out) return;

    // Header and first record go out in one write so a concurrent first writer can never split them;
    // if two processes both see an empty file, the second header lands between records and the
    // reader skips it (load_disk_cache_locked)
    if (write_header)
    {
        DiskCacheHeader header;
        std::memcpy(header.magic, DISK_CACHE_MAGIC, sizeof(header.magic));
        header.format = DISK_CACHE_FORMAT;
        header.record_size = sizeof(DiskCacheRecordV1);
        char buf[sizeof(header) + sizeof(record)];
        std::memcpy(buf, &header, sizeof(header));
        std::memcpy(buf + sizeof(header), &record, sizeof(record));
        out.write(buf, sizeof(buf));
    }
    else
        out.write((const char*) &record, sizeof(record));
}

bool launch_from_disk_cache
(
    uint64_t hash,
    const std::vector<CoopAutotuneCandidate>& candidates,
    CoopAutotuneLaunch* launch_config
)
{
    std::lock_guard<std::mutex> lock(disk_mutex);
    load_disk_cache_locked();

    auto lookup = disk_cache.find(hash);
    if (lookup == disk_cache.end()) return false;

    const DiskCacheRecordV1& record = lookup->second;
    #ifdef CACHEDEBUG
    printf
    (
        "coop_autotune cache lookup: hash=%016llx tag=%d block_dim=%d num_sms=%d concurrency=%d\n",
        (unsigned long long) record.hash,
        record.tag,
        record.block_dim,
        record.num_sms,
        record.concurrency
    );
    #endif

    for (const CoopAutotuneCandidate& candidate : candidates)
    {
        if (candidate.tag != record.tag) continue;
        if (candidate.block_dim != record.block_dim) continue;
        if (record.num_sms < 1 || record.num_sms > candidate.max_num_sms) continue;

        int max_concurrency = MAX(candidate.max_concurrency, 1);
        int total_sms = candidate.total_sms > 0 ? candidate.total_sms : candidate.max_num_sms;
        int expected_concurrency = MAX(MIN(total_sms / record.num_sms, max_concurrency), 1);
        if (record.concurrency != expected_concurrency) continue;

        *launch_config =
        {
            candidate.kernel,
            record.block_dim,
            record.num_sms,
            record.concurrency,
            record.tag
        };
        #ifdef CACHEDEBUG
        printf
        (
            "coop_autotune cache hit: hash=%016llx tag=%d block_dim=%d num_sms=%d concurrency=%d\n",
            (unsigned long long) record.hash,
            launch_config->tag,
            launch_config->block_dim,
            launch_config->num_sms,
            launch_config->concurrency
        );
        #endif
        return true;
    }

    #ifdef CACHEDEBUG
    printf
    (
        "coop_autotune cache rejected: hash=%016llx tag=%d block_dim=%d num_sms=%d concurrency=%d\n",
        (unsigned long long) record.hash,
        record.tag,
        record.block_dim,
        record.num_sms,
        record.concurrency
    );
    #endif
    return false;
}

void store_disk_cache(uint64_t hash, const CoopAutotuneLaunch& launch_config)
{
    DiskCacheRecordV1 record =
    {
        hash,
        launch_config.tag,
        launch_config.block_dim,
        launch_config.num_sms,
        launch_config.concurrency,
        0,
        0
    };

    std::lock_guard<std::mutex> lock(disk_mutex);
    load_disk_cache_locked();
    disk_cache[hash] = record;
    append_disk_cache_locked(record);

    #ifdef CACHEDEBUG
    printf
    (
        "coop_autotune cache store: hash=%016llx tag=%d block_dim=%d num_sms=%d concurrency=%d\n",
        (unsigned long long) record.hash,
        record.tag,
        record.block_dim,
        record.num_sms,
        record.concurrency
    );
    #endif
}

// Candidates in one autotune session share the same input tensors, so back-to-back timed launches
// keep each other's operands mutually warm in L2 regardless of production's actual scattered,
// per-token-random expert access pattern. The buffer lives only for the duration of one tuning
// session and is allocated through the Torch caching allocator: a raw cudaMalloc would fail
// whenever Torch has the device's VRAM reserved in its pool, even with plenty of it free.
struct ThrashBuffer
{
    at::Tensor tensor;
    void* ptr = nullptr;
    size_t size = 0;
};

ThrashBuffer alloc_thrash_buffer()
{
    int device;
    cuda_check(cudaGetDevice(&device));

    int l2_bytes = 0;
    cuda_check(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device));
    size_t base = (size_t) (l2_bytes > 0 ? l2_bytes : 64 * 1024 * 1024);

    // 2x the reported L2 capacity to reliably evict prior residents regardless of
    // associativity/replacement-policy quirks; fall back to 1x, then to no thrashing at all,
    // if the device is too full (a warm-cache-biased tune beats an OOM crash)
    for (size_t size : { base * 2, base })
    {
        try
        {
            ThrashBuffer buf;
            buf.tensor = at::empty
            (
                { (int64_t) size },
                at::TensorOptions().dtype(at::kByte).device(at::kCUDA, device)
            );
            buf.ptr = buf.tensor.data_ptr();
            buf.size = size;
            return buf;
        }
        catch (const c10::Error&) {}
    }
    TORCH_WARN
    (
        "CoopKernelAutotuner: could not allocate an L2 thrash buffer on device ", device,
        "; timing candidates with warm cache"
    );
    return {};
}

void thrash_l2(const ThrashBuffer& buf, cudaStream_t stream)
{
    if (!buf.ptr) return;
    cuda_check(cudaMemsetAsync(buf.ptr, 0, buf.size, stream));
}

float trimmed_mean(std::vector<float>& samples)
{
    TORCH_CHECK(!samples.empty(), "CoopKernelAutotuner: no timing samples");
    std::sort(samples.begin(), samples.end());

    size_t trim = samples.size() / 4;
    size_t begin = trim;
    size_t end = samples.size() - trim;
    if (begin >= end)
    {
        begin = 0;
        end = samples.size();
    }

    double sum = 0.0;
    for (size_t i = begin; i < end; ++i) sum += samples[i];
    return (float) (sum / (double) (end - begin));
}

void measure_candidate_sample
(
    ExpandedCandidate& candidate,
    void** kernel_args,
    size_t smem,
    cudaStream_t stream,
    int repeats,
    cudaEvent_t start,
    cudaEvent_t end,
    const ThrashBuffer& thrash_buf
)
{
    thrash_l2(thrash_buf, stream);
    cuda_check(cudaEventRecord(start, stream));
    for (int i = 0; i < repeats; ++i)
    {
        cuda_check(EXL3_COOP_LAUNCH
        (
            candidate.kernel,
            dim3(candidate.num_sms, 1, candidate.concurrency),
            candidate.block_dim,
            kernel_args,
            smem,
            stream
        ));
        if (debug_autotune())
        {
            fprintf(stderr, "[measure] grid=%dx%d block=%d rep=%d/%d ... ",
                    candidate.num_sms, candidate.concurrency, candidate.block_dim, i + 1, repeats);
            fflush(stderr);
            cuda_check(cudaStreamSynchronize(stream));
            fprintf(stderr, "ok\n");
        }
    }
    cuda_check(cudaEventRecord(end, stream));
    cuda_check(cudaEventSynchronize(end));

    float ms = 0.0f;
    cuda_check(cudaEventElapsedTime(&ms, start, end));
    candidate.samples.push_back(ms / (float) repeats);
}

void keep_best(std::vector<ExpandedCandidate>& candidates, size_t limit)
{
    for (ExpandedCandidate& candidate : candidates)
        candidate.latency = trimmed_mean(candidate.samples);

    std::sort
    (
        candidates.begin(),
        candidates.end(),
        [] (const ExpandedCandidate& a, const ExpandedCandidate& b)
        {
            return a.latency < b.latency;
        }
    );
    if (candidates.size() > limit) candidates.resize(limit);
}

void measure_stage
(
    std::vector<ExpandedCandidate>& candidates,
    void** kernel_args,
    size_t smem,
    cudaStream_t stream,
    int rounds,
    int repeats,
    size_t keep,
    cudaEvent_t start,
    cudaEvent_t end,
    const ThrashBuffer& thrash_buf,
    bool probe = true
)
{
    TORCH_CHECK(!candidates.empty(), "CoopKernelAutotuner: no candidates in stage");

    for (ExpandedCandidate& candidate : candidates)
    {
        candidate.samples.clear();
        candidate.samples.reserve(rounds);
        if (probe)
        {
            CoopKernelAutotuner::raise_smem_limit(candidate.kernel, smem);

            // One untimed launch avoids first-use effects from contaminating the first measured round.
            cuda_check(EXL3_COOP_LAUNCH
            (
                candidate.kernel,
                dim3(candidate.num_sms, 1, candidate.concurrency),
                candidate.block_dim,
                kernel_args,
                smem,
                stream
            ));
            if (debug_autotune())
            {
                fprintf(stderr, "[autotune probe] kernel=%p grid=%dx%dx%d block=%d smem=%zu ... ",
                        candidate.kernel, candidate.num_sms, 1, candidate.concurrency, candidate.block_dim, smem);
                fflush(stderr);
                cuda_check(cudaStreamSynchronize(stream));
                fprintf(stderr, "ok\n");
            }
        }
    }
    if (probe) cuda_check(cudaStreamSynchronize(stream));

    std::vector<int> order(candidates.size());
    std::iota(order.begin(), order.end(), 0);

    for (int round = 0; round < rounds; ++round)
    {
        size_t n = order.size();
        size_t step = 2 * (size_t) round + 1;
        while (std::gcd(step, n) != 1) step += 2;
        size_t pos = ((uint64_t) round * 1103515245ull + 12345ull) % n;

        for (size_t i = 0; i < n; ++i)
        {
            measure_candidate_sample
            (
                candidates[order[pos]],
                kernel_args,
                smem,
                stream,
                repeats,
                start,
                end,
                thrash_buf
            );
            pos = (pos + step) % n;
        }
    }

    keep_best(candidates, keep);
}

static void push_unique_sms
(
    std::vector<ExpandedCandidate>& out,
    const CoopAutotuneCandidate& base,
    int num_sms
)
{
    if (num_sms < 1 || num_sms > base.max_num_sms) return;
    int max_concurrency = MAX(base.max_concurrency, 1);
    int total_sms = base.total_sms > 0 ? base.total_sms : base.max_num_sms;
    int concurrency = MAX(MIN(total_sms / num_sms, max_concurrency), 1);
    for (const ExpandedCandidate& e : out)
    {
        if (e.tag == base.tag && e.num_sms == num_sms && e.concurrency == concurrency) return;
    }
    out.push_back({ base.kernel, base.block_dim, num_sms, concurrency, base.tag, 0.0f, {} });
}

// Structural grid candidates for one shape: instead of stepping num_sms by 2 across the whole GPU,
// target the exact points where Stream-K column straddling vanishes (multiples / wave divisors of
// tiles_n = N / TILESIZE_N) and where mgemm concurrency (floor(total_sms / c)) packs the GPU,
// plus a compact fractional safety net.
static void expand_structural_candidates
(
    std::vector<ExpandedCandidate>& out,
    const CoopAutotuneCandidate& base,
    size_t numel_B
)
{
    int max_concurrency = MAX(base.max_concurrency, 1);
    int total_sms = base.total_sms > 0 ? base.total_sms : base.max_num_sms;
    int tiles_n = base.tiles_n;

    push_unique_sms(out, base, base.max_num_sms);

    if (max_concurrency == 1)
    {
        int total_tiles = (int) (numel_B / (size_t) base.block_dim / 16);
        int min_num_sms = MAX(2, MIN(total_tiles / 32, base.max_num_sms) / 2 * 2);

        if (tiles_n > 0)
        {
            // Zero-straddle multiples k * tiles_n <= max_num_sms (including the 85..100% band),
            // prioritizing the largest counts down to min_num_sms / 75% of max_num_sms
            int k_max = base.max_num_sms / tiles_n;
            int floor_sms = MAX(2, MIN(min_num_sms, base.max_num_sms * 3 / 4));
            int added = 0;
            for (int k = k_max; k >= 1 && added < 6; --k)
            {
                int v = k * tiles_n;
                if (v < floor_sms && added >= 2) break;
                push_unique_sms(out, base, v);
                ++added;
            }
            // Zero-straddle wave divisors of tiles_n (whole N-columns per SM, zero split-K locks)
            for (int w = 1; w <= 4; ++w)
            {
                int v0 = tiles_n / w;
                int v1 = (tiles_n + w - 1) / w;
                if (v0 >= min_num_sms) push_unique_sms(out, base, v0);
                if (v1 >= min_num_sms) push_unique_sms(out, base, v1);
            }
        }

        // Compact fractional safety net for awkward tiles_n or power-limited sweet spots
        if (min_num_sms < base.max_num_sms)
        {
            static const int fracs[][2] = { {7, 8}, {3, 4}, {5, 8}, {1, 2}, {3, 8}, {1, 4} };
            for (const auto& f : fracs)
            {
                int v = MAX(2, (base.max_num_sms * f[0] / f[1]) & ~1);
                if (v >= min_num_sms) push_unique_sms(out, base, v);
            }
        }
    }
    else
    {
        // Multi-matrix (mgemm): exact concurrency cliff points floor(total_sms / c) where
        // c * num_sms maximizes SM utilization, plus zero-straddle tiles_n multiples at each cliff
        if (max_concurrency >= total_sms || base.max_num_sms == 1)
            push_unique_sms(out, base, 1);

        int c_limit = MIN(max_concurrency, total_sms);
        int prev_waves = -1;
        for (int c = 1; c <= c_limit; ++c)
        {
            int waves = (max_concurrency + c - 1) / c;
            if (c > 8 && waves == prev_waves) continue;
            prev_waves = waves;

            int cliff = MIN(base.max_num_sms, total_sms / c);
            if (cliff < 1) continue;
            push_unique_sms(out, base, cliff);

            if (tiles_n > 0)
            {
                int k = cliff / tiles_n;
                if (k >= 1)
                {
                    int v = k * tiles_n;
                    if (MAX(MIN(total_sms / v, max_concurrency), 1) == c)
                        push_unique_sms(out, base, v);
                }
                for (int w = 1; w <= 2; ++w)
                {
                    int v = tiles_n / w;
                    if (v >= 1 && v <= cliff && MAX(MIN(total_sms / v, max_concurrency), 1) == c)
                        push_unique_sms(out, base, v);
                }
            }
        }

        if (max_concurrency <= 2 && base.max_num_sms >= 8)
        {
            push_unique_sms(out, base, (base.max_num_sms * 3 / 4) & ~1);
            push_unique_sms(out, base, (base.max_num_sms / 2) & ~1);
        }
    }
}

CoopAutotuneLaunch tune
(
    const std::vector<CoopAutotuneCandidate>& base_candidates,
    void** kernel_args,
    size_t smem,
    cudaStream_t stream,
    size_t numel_B
)
{
    TORCH_CHECK(!base_candidates.empty(), "CoopKernelAutotuner: no candidates");
    for (const CoopAutotuneCandidate& base : base_candidates)
    {
        TORCH_CHECK(base.kernel, "CoopKernelAutotuner: null kernel candidate");
        TORCH_CHECK(base.block_dim > 0, "CoopKernelAutotuner: invalid block_dim");
        TORCH_CHECK(base.max_num_sms > 0, "CoopKernelAutotuner: invalid max_num_sms");
    }

    // One buffer for the whole session, freed (back to the Torch pool) when tune() returns
    ThrashBuffer thrash_buf = alloc_thrash_buffer();

    cudaEvent_t start;
    cudaEvent_t end;
    cuda_check(cudaEventCreate(&start));
    cuda_check(cudaEventCreate(&end));

    int repeats = 8;
    if (numel_B > 1e6) repeats = 5;
    if (numel_B > 1e7) repeats = 4;
    if (numel_B > 1e8) repeats = 3;
    if (numel_B > 2e8) repeats = 2;
    int max_rounds = 16;
    if (numel_B > 1e6) max_rounds = 12;
    if (numel_B > 1e7) max_rounds = 8;
    if (numel_B > 1e8) max_rounds = 5;
    if (numel_B > 2e8) max_rounds = 2;
    int max_cands = 5;
    if (numel_B > 1e7) max_cands = 4;
    if (numel_B > 1e8) max_cands = 3;
    if (numel_B > 2e8) max_cands = 2;

    // Phase 1: screen all compatible kernel shapes at 2 anchor grid sizes and keep the top 2-3 shapes
    std::vector<const CoopAutotuneCandidate*> active_shapes;
    if (base_candidates.size() <= 2)
    {
        for (const CoopAutotuneCandidate& base : base_candidates)
            active_shapes.push_back(&base);
    }
    else
    {
        std::vector<ExpandedCandidate> anchors;
        for (const CoopAutotuneCandidate& base : base_candidates)
        {
            int max_concurrency = MAX(base.max_concurrency, 1);
            int total_sms = base.total_sms > 0 ? base.total_sms : base.max_num_sms;
            if (max_concurrency == 1)
            {
                push_unique_sms(anchors, base, base.max_num_sms);
                int alt = 0;
                if (base.tiles_n > 0)
                {
                    int k = (base.max_num_sms - 1) / base.tiles_n;
                    if (k >= 1 && k * base.tiles_n >= base.max_num_sms / 2)
                        alt = k * base.tiles_n;
                }
                if (alt == 0 && base.max_num_sms >= 8)
                    alt = MAX(2, (base.max_num_sms * 3 / 4) & ~1);
                if (alt > 0) push_unique_sms(anchors, base, alt);
            }
            else
            {
                int c_full = MAX(1, MIN(base.max_num_sms, total_sms / max_concurrency));
                push_unique_sms(anchors, base, c_full);
                if (max_concurrency >= 2)
                {
                    int c_half = MAX(1, MIN(base.max_num_sms, total_sms / MAX(1, max_concurrency / 2)));
                    push_unique_sms(anchors, base, c_half);
                }
                push_unique_sms(anchors, base, base.max_num_sms);
            }
        }

        measure_stage(anchors, kernel_args, smem, stream, MIN(2, max_rounds), repeats, anchors.size(), start, end, thrash_buf, true);

        float best_anchor = anchors[0].latency;
        for (const ExpandedCandidate& a : anchors)
        {
            bool seen = false;
            for (const CoopAutotuneCandidate* s : active_shapes)
                if (s->tag == a.tag) { seen = true; break; }
            if (seen) continue;
            if (active_shapes.size() >= 3) break;
            if (active_shapes.size() >= 2 && a.latency > best_anchor * 1.15f) break;
            for (const CoopAutotuneCandidate& base : base_candidates)
                if (base.tag == a.tag) { active_shapes.push_back(&base); break; }
        }
    }

    // Phase 2: expand structural num_sms / concurrency candidates for the surviving shapes only
    std::vector<ExpandedCandidate> candidates;
    for (const CoopAutotuneCandidate* base : active_shapes)
        expand_structural_candidates(candidates, *base, numel_B);
    TORCH_CHECK(!candidates.empty(), "CoopKernelAutotuner: no candidates");

    if (candidates.size() > 1)
    {
        bool probed = (base_candidates.size() > 2);
        if (candidates.size() > (size_t) max_cands)
        {
            measure_stage(candidates, kernel_args, smem, stream, MIN(3, max_rounds), repeats, (size_t) max_cands, start, end, thrash_buf, !probed);
            probed = true;
        }
        if (candidates.size() > 2 && max_cands > 2)
        {
            measure_stage(candidates, kernel_args, smem, stream, MIN(6, max_rounds), repeats, 2, start, end, thrash_buf, !probed);
            probed = true;
        }
        if (candidates.size() > 1)
        {
            measure_stage(candidates, kernel_args, smem, stream, MIN(12, max_rounds), repeats, 1, start, end, thrash_buf, !probed);
            probed = true;
        }
    }

    cuda_check(cudaEventDestroy(start));
    cuda_check(cudaEventDestroy(end));

    const ExpandedCandidate& best = candidates[0];
    return { best.kernel, best.block_dim, best.num_sms, best.concurrency, best.tag };
}

}  // namespace

// The attribute is a single value per kernel and the last write wins, while one kernel can launch with
// different requests (ROCm sizes the request per call, exl3_gemm.cu). The limit is only ever raised, so
// every size a kernel has launched with stays valid, also for launches replayed from a graph
void CoopKernelAutotuner::raise_smem_limit(void* kernel, size_t smem)
{
    int device;
    cuda_check(cudaGetDevice(&device));

    size_t& limit = smem_limit[{device, kernel}];
    if (smem <= limit) return;

    cuda_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
    limit = smem;
}

bool CoopKernelAutotuner::launch_locked
(
    uint64_t hash,
    void** kernel_args,
    size_t smem,
    cudaStream_t stream,
    CoopAutotuneLaunch* out_launch_config
)
{
    CoopAutotuneLaunch launch_config;
    hash = salt_hash(hash);

    {
        auto lookup = launch_cache.find(hash);
        if (lookup == launch_cache.end()) return false;
        launch_config = lookup->second;
    }

    raise_smem_limit(launch_config.kernel, smem);
    cuda_check(EXL3_COOP_LAUNCH
    (
        launch_config.kernel,
        dim3(launch_config.num_sms, 1, launch_config.concurrency),
        launch_config.block_dim,
        kernel_args,
        smem,
        stream
    ));

    if (out_launch_config) *out_launch_config = launch_config;
    return true;
}

CoopAutotuneLaunch CoopKernelAutotuner::launch
(
    uint64_t hash,
    const std::vector<CoopAutotuneCandidate>& candidates,
    void** kernel_args,
    size_t smem,
    cudaStream_t stream,
    size_t numel_B
)
{
    CoopAutotuneLaunch launch_config;
    uint64_t salted_hash = salt_hash(hash);

    if (launch_locked(hash, kernel_args, smem, stream, &launch_config))
        return launch_config;

    if (launch_from_disk_cache(salted_hash, candidates, &launch_config))
    {
        launch_cache[salted_hash] = launch_config;
        raise_smem_limit(launch_config.kernel, smem);
        cuda_check(EXL3_COOP_LAUNCH
        (
            launch_config.kernel,
            dim3(launch_config.num_sms, 1, launch_config.concurrency),
            launch_config.block_dim,
            kernel_args,
            smem,
            stream
        ));
        return launch_config;
    }

    {
        launch_config = tune(candidates, kernel_args, smem, stream, numel_B);
        auto inserted = launch_cache.emplace(salted_hash, launch_config);
        launch_config = inserted.first->second;
    }
    store_disk_cache(salted_hash, launch_config);

    raise_smem_limit(launch_config.kernel, smem);
    cuda_check(EXL3_COOP_LAUNCH
    (
        launch_config.kernel,
        dim3(launch_config.num_sms, 1, launch_config.concurrency),
        launch_config.block_dim,
        kernel_args,
        smem,
        stream
    ));

    return launch_config;
}
