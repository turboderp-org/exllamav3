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
#include "../compat.cuh"
#include "../rtc_kernel.h"
#include "exl3_devctx.cuh"

//#define CACHEDEBUG 1

namespace
{

constexpr uint64_t COOP_AUTOTUNE_VERSION = 12;
constexpr char DISK_CACHE_MAGIC[8] = { 'E', 'X', '3', 'A', 'T', 'U', 'N', 'E' };
constexpr uint32_t DISK_CACHE_FORMAT = 1;

struct ExpandedCandidate
{
    void* kernel;
    int block_dim;
    int num_sms;
    int concurrency;
    int tag;
    int smem;
    bool non_coop;
    bool is_rtc;
    void** kernel_args;
    float latency_penalty;
    float latency;
    std::vector<float> samples;
};

static inline cudaError_t launch_autotune_kernel
(
    void* kernel,
    int gx,
    int gz,
    int block_dim,
    void** kernel_args,
    size_t csmem,
    bool non_coop,
    bool is_rtc,
    cudaStream_t stream
)
{
    if (is_rtc)
    {
        const RTCKernel* k = static_cast<const RTCKernel*>(kernel);
        if (non_coop)
            k->launch(gx, 1, gz, kernel_args, stream, (int) csmem);
        else
            k->launch_cooperative(gx, 1, gz, kernel_args, stream, (int) csmem);
        return cudaSuccess;
    }
    if (non_coop)
        return cudaLaunchKernel(kernel, dim3(gx, 1, gz), dim3(block_dim), kernel_args, csmem, stream);
    return EXL3_COOP_LAUNCH(kernel, dim3(gx, 1, gz), block_dim, kernel_args, csmem, stream);
}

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

        if (candidate.fixed_grid)
        {
            int expected_grid = candidate.non_coop ? candidate.grid_x : candidate.max_num_sms;
            if (record.num_sms != expected_grid) continue;
            if (record.concurrency != 1) continue;
        }
        else if (candidate.non_coop)
        {
            int max_ks = MAX(candidate.max_ksplit, 1);
            if (record.num_sms != candidate.grid_x) continue;
            if (record.concurrency < 1 || record.concurrency > max_ks) continue;
        }
        else
        {
            if (record.num_sms < 1 || record.num_sms > candidate.max_num_sms) continue;

            int max_concurrency = MAX(candidate.max_concurrency, 1);
            int total_sms = candidate.total_sms > 0 ? candidate.total_sms : candidate.max_num_sms;
            int expected_concurrency = MAX(MIN(total_sms / record.num_sms, max_concurrency), 1);
            if (record.concurrency != expected_concurrency) continue;
        }

        *launch_config =
        {
            candidate.kernel,
            record.block_dim,
            record.num_sms,
            record.concurrency,
            record.tag,
            candidate.smem,
            candidate.non_coop,
            candidate.is_rtc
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

// Clean read-only L2 eviction: reads existing read-only GPU tensors (registered via non-owning
// weak references) to flush L2 with CLEAN lines and ZERO temporary VRAM allocation. Using
// cudaMemsetAsync instead would fill large L2 caches (72-128 MB on Ada/Blackwell) with dirty
// lines, causing subsequent cold reads to pay 2x DRAM traffic (read + writeback) and distorting
// kernel selection. Only when too few existing read-only tensors are registered (e.g. standalone
// single-tensor benchmarks) do we fall back to a temporary buffer, and only if cudaMemGetInfo
// shows >= 512 MiB of free VRAM headroom so autotuning never causes OOM.

std::mutex ro_pool_mutex;
std::vector<c10::weak_intrusive_ptr<c10::TensorImpl>> ro_pool[MAX_DEVICES];

__device__ uint32_t g_l2_thrash_sink;

__global__ void thrash_l2_read_kernel(const uint4* __restrict__ ptr, size_t count_u4)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t) gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (; idx < count_u4; idx += stride)
    {
#if defined(USE_ROCM)
        uint4 v = ptr[idx];
#else
        uint4 v = __ldcg(ptr + idx);
#endif
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc ^= __shfl_xor_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0 && acc == 0x13579bdfu)
        g_l2_thrash_sink = acc;
}

struct ThrashRegion
{
    const void* ptr = nullptr;
    size_t bytes = 0;
};

struct ThrashPlan
{
    std::vector<at::Tensor> pinned;     // keeps donor / fallback tensors alive through tune()
    std::vector<ThrashRegion> regions;
    const void* warm_ptr = nullptr;     // activation tensor A to re-warm in L2 after evicting B
    size_t warm_bytes = 0;
    size_t target_bytes = 0;
    int num_sms = 1;
    bool used_fallback_alloc = false;

    bool active() const { return !regions.empty(); }
};

ThrashPlan acquire_thrash_plan
(
    const void* exclude_ptr,
    size_t exclude_bytes,
    const void* warm_ptr,
    size_t warm_bytes
)
{
    int device = 0;
    cuda_check(cudaGetDevice(&device));

    int l2_bytes = 0;
    cuda_check(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device));
    int num_sms = 1;
    cuda_check(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device));
    size_t base = (size_t) (l2_bytes > 0 ? l2_bytes : 64 * 1024 * 1024);
    size_t target = base * 2;

    ThrashPlan plan;
    plan.warm_ptr = warm_ptr;
    plan.warm_bytes = warm_bytes;
    plan.target_bytes = target;
    plan.num_sms = MAX(num_sms, 1);

    size_t collected = 0;
    uintptr_t ex0 = (uintptr_t) exclude_ptr;
    uintptr_t ex1 = ex0 + exclude_bytes;

    if (device >= 0 && device < MAX_DEVICES)
    {
        std::lock_guard<std::mutex> lock(ro_pool_mutex);
        auto& pool = ro_pool[device];
        size_t write_idx = 0;
        for (size_t i = 0; i < pool.size(); ++i)
        {
            auto impl = pool[i].lock();
            if (!impl) continue;
            pool[write_idx++] = pool[i];

            if (collected >= target) continue;
            at::Tensor t(std::move(impl));
            if (!t.is_cuda() || t.get_device() != device || !t.is_contiguous()) continue;
            size_t nb = (size_t) t.nbytes();
            const void* ptr = t.data_ptr();
            if (!ptr || nb < 16) continue;
            uintptr_t a0 = (uintptr_t) ptr;
            uintptr_t a1 = a0 + nb;
            if (exclude_ptr && exclude_bytes && a0 < ex1 && ex0 < a1) continue;

            plan.regions.push_back({ ptr, nb });
            plan.pinned.push_back(std::move(t));
            collected += nb;
        }
        pool.erase(pool.begin() + write_idx, pool.end());
    }

    // Only allocate a temporary buffer if existing read-only weights don't cover at least 1x L2,
    // AND only when free VRAM comfortably exceeds the allocation + 512 MiB headroom.
    if (collected < base)
    {
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess)
        {
            (void) cudaGetLastError();
            free_bytes = 0;
        }
        constexpr size_t HEADROOM = 512ull * 1024 * 1024;
        for (size_t want : { target - collected, base - collected })
        {
            if (want == 0 || free_bytes < want + HEADROOM) continue;
            try
            {
                at::Tensor buf = at::empty
                (
                    { (int64_t) want },
                    at::TensorOptions().dtype(at::kByte).device(at::kCUDA, device)
                );
                plan.regions.push_back({ buf.data_ptr(), want });
                plan.pinned.push_back(std::move(buf));
                plan.used_fallback_alloc = true;
                collected += want;
                break;
            }
            catch (const c10::Error&) {}
        }
    }

    return plan;
}

void thrash_l2(const ThrashPlan& plan, cudaStream_t stream)
{
    if (plan.regions.empty()) return;
    size_t remaining = plan.target_bytes;
    constexpr int BLOCK = 256;
    const int max_grid = plan.num_sms * 4;
    for (const ThrashRegion& r : plan.regions)
    {
        if (remaining == 0) break;
        uintptr_t p = (uintptr_t) r.ptr;
        uintptr_t aligned = (p + 15u) & ~(uintptr_t) 15u;
        size_t skip = (size_t) (aligned - p);
        if (skip >= r.bytes) continue;
        size_t avail = r.bytes - skip;
        size_t take = MIN(avail, remaining);
        size_t count_u4 = take >> 4;
        if (count_u4 == 0) continue;
        int grid = (int) MIN((size_t) max_grid, (count_u4 + BLOCK - 1) / BLOCK);
        thrash_l2_read_kernel<<<grid, BLOCK, 0, stream>>>((const uint4*) aligned, count_u4);
        remaining -= count_u4 << 4;
    }
    // Re-warm the small activation tensor A in L2 so timing matches real inference (where A was
    // just produced by the prior norm/activation op and sits hot in L2 while weights B are cold).
    if (plan.warm_ptr && plan.warm_bytes >= 16)
    {
        uintptr_t p = (uintptr_t) plan.warm_ptr;
        uintptr_t aligned = (p + 15u) & ~(uintptr_t) 15u;
        size_t skip = (size_t) (aligned - p);
        if (skip < plan.warm_bytes)
        {
            size_t count_u4 = (plan.warm_bytes - skip) >> 4;
            if (count_u4 > 0)
            {
                int grid = (int) MIN((size_t) max_grid, (count_u4 + BLOCK - 1) / BLOCK);
                thrash_l2_read_kernel<<<grid, BLOCK, 0, stream>>>((const uint4*) aligned, count_u4);
            }
        }
    }
    cuda_check(cudaPeekAtLastError());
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
    const ThrashPlan& thrash_plan
)
{
    size_t csmem = candidate.smem >= 0 ? (size_t) candidate.smem : smem;
    void** cargs = candidate.kernel_args ? candidate.kernel_args : kernel_args;
    thrash_l2(thrash_plan, stream);
    cuda_check(cudaEventRecord(start, stream));
    for (int i = 0; i < repeats; ++i)
    {
        cuda_check(launch_autotune_kernel
        (
            candidate.kernel,
            candidate.num_sms,
            candidate.concurrency,
            candidate.block_dim,
            cargs,
            csmem,
            candidate.non_coop,
            candidate.is_rtc,
            stream
        ));
        if (debug_autotune())
        {
            fprintf(stderr, "[measure] tag=%d grid=%dx%d block=%d non_coop=%d rep=%d/%d ... ",
                    candidate.tag, candidate.num_sms, candidate.concurrency, candidate.block_dim,
                    (int) candidate.non_coop, i + 1, repeats);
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
        candidate.latency = trimmed_mean(candidate.samples) * candidate.latency_penalty;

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
    const ThrashPlan& thrash_plan,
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
            size_t csmem = candidate.smem >= 0 ? (size_t) candidate.smem : smem;
            void** cargs = candidate.kernel_args ? candidate.kernel_args : kernel_args;
            CoopKernelAutotuner::raise_smem_limit(candidate.kernel, csmem, candidate.is_rtc);

            // One untimed launch avoids first-use effects from contaminating the first measured round.
            cuda_check(launch_autotune_kernel
            (
                candidate.kernel,
                candidate.num_sms,
                candidate.concurrency,
                candidate.block_dim,
                cargs,
                csmem,
                candidate.non_coop,
                candidate.is_rtc,
                stream
            ));
            if (debug_autotune())
            {
                fprintf(stderr, "[autotune probe] tag=%d kernel=%p grid=%dx%dx%d block=%d smem=%zu non_coop=%d ... ",
                        candidate.tag, candidate.kernel, candidate.num_sms, 1, candidate.concurrency,
                        candidate.block_dim, csmem, (int) candidate.non_coop);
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
                thrash_plan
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
    out.push_back({ base.kernel, base.block_dim, num_sms, concurrency, base.tag, base.smem, false, base.is_rtc, base.kernel_args, base.latency_penalty, 0.0f, {} });
}

static void push_unique_ksplit
(
    std::vector<ExpandedCandidate>& out,
    const CoopAutotuneCandidate& base,
    int ksplit
)
{
    int max_ks = MAX(base.max_ksplit, 1);
    if (ksplit < 1 || ksplit > max_ks) return;
    int gx = base.grid_x;
    if (gx < 1) return;
    for (const ExpandedCandidate& e : out)
    {
        if (e.tag == base.tag && e.num_sms == gx && e.concurrency == ksplit) return;
    }
    out.push_back({ base.kernel, base.block_dim, gx, ksplit, base.tag, base.smem, true, base.is_rtc, base.kernel_args, base.latency_penalty, 0.0f, {} });
}

static void push_unique_fixed
(
    std::vector<ExpandedCandidate>& out,
    const CoopAutotuneCandidate& base
)
{
    int gx = base.non_coop ? base.grid_x : base.max_num_sms;
    if (gx < 1) return;
    for (const ExpandedCandidate& e : out)
    {
        if (e.tag == base.tag && e.num_sms == gx && e.concurrency == 1) return;
    }
    out.push_back({ base.kernel, base.block_dim, gx, 1, base.tag, base.smem, base.non_coop, base.is_rtc, base.kernel_args, base.latency_penalty, 0.0f, {} });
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
    if (base.fixed_grid)
    {
        push_unique_fixed(out, base);
        return;
    }

    if (base.non_coop)
    {
        int tiles_n = base.grid_x;
        int total_sms = base.total_sms > 0 ? base.total_sms : 1;
        int max_ks = MAX(base.max_ksplit, 1);
        for (int w : { 1, 2, 3, 4, 6, 8 })
        {
            int k_lo = (w * total_sms) / tiles_n;
            int k_hi = (w * total_sms + tiles_n - 1) / tiles_n;
            if (k_lo >= 1) push_unique_ksplit(out, base, k_lo);
            if (k_hi >= 1) push_unique_ksplit(out, base, k_hi);
        }
        int ks_cap = MIN(max_ks, MAX(1, (8 * total_sms + tiles_n - 1) / tiles_n));
        for (int ks : { 1, 2, 3, 4, 6, 8, 12, 16, 24, 32 })
            if (ks <= ks_cap) push_unique_ksplit(out, base, ks);
        if (out.empty()) push_unique_ksplit(out, base, 1);
        return;
    }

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
    size_t numel_B,
    const void* exclude_ptr,
    size_t exclude_bytes,
    const void* warm_ptr,
    size_t warm_bytes
)
{
    TORCH_CHECK(!base_candidates.empty(), "CoopKernelAutotuner: no candidates");
    for (const CoopAutotuneCandidate& base : base_candidates)
    {
        TORCH_CHECK(base.kernel, "CoopKernelAutotuner: null kernel candidate");
        TORCH_CHECK(base.block_dim > 0, "CoopKernelAutotuner: invalid block_dim");
        TORCH_CHECK(base.max_num_sms > 0, "CoopKernelAutotuner: invalid max_num_sms");
    }

    // Build a clean read-only L2 eviction plan from existing weight tensors (zero VRAM alloc
    // during model inference; safe fallback only when plenty of free VRAM exists).
    ThrashPlan thrash_plan = acquire_thrash_plan(exclude_ptr, exclude_bytes, warm_ptr, warm_bytes);
    if (thrash_plan.used_fallback_alloc)
    {
        // Flush any dirty L2 lines left by prior caching-allocator reuse of the fallback buffer
        thrash_l2(thrash_plan, stream);
        cuda_check(cudaStreamSynchronize(stream));
    }

    cudaEvent_t start;
    cudaEvent_t end;
    cuda_check(cudaEventCreate(&start));
    cuda_check(cudaEventCreate(&end));

    // When clean L2 eviction is active, time 1 launch per flush so every sample is 100% cold-L2
    // (multiple back-to-back repeats after one flush would hit warm L2 on repeats 1..N-1).
    int repeats = thrash_plan.active() ? 1 : 8;
    if (!thrash_plan.active())
    {
        if (numel_B > 1e6) repeats = 5;
        if (numel_B > 1e7) repeats = 4;
        if (numel_B > 1e8) repeats = 3;
        if (numel_B > 2e8) repeats = 2;
    }
    int max_rounds = 16;
    if (numel_B > 1e6) max_rounds = 12;
    if (numel_B > 1e7) max_rounds = 8;
    if (numel_B > 1e8) max_rounds = thrash_plan.active() ? 8 : 5;
    if (numel_B > 2e8) max_rounds = thrash_plan.active() ? 4 : 2;
    int max_cands = 5;
    if (numel_B > 1e7) max_cands = 4;
    if (numel_B > 1e8) max_cands = thrash_plan.active() ? 4 : 3;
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
            int total_sms = base.total_sms > 0 ? base.total_sms : base.max_num_sms;
            if (base.fixed_grid)
            {
                push_unique_fixed(anchors, base);
                continue;
            }
            if (base.non_coop)
            {
                int tiles_n = base.grid_x;
                int max_ks = MAX(base.max_ksplit, 1);
                if (tiles_n * 2 >= total_sms) push_unique_ksplit(anchors, base, 1);
                // Use floor(w * total_sms / tiles_n) so anchor grids fit cleanly inside w
                // co-resident waves without spilling a small trailing partial wave.
                for (int w : { 1, 2, 3, 4 })
                    push_unique_ksplit(anchors, base, MAX(1, MIN((w * total_sms) / tiles_n, max_ks)));
                continue;
            }
            int max_concurrency = MAX(base.max_concurrency, 1);
            if (max_concurrency == 1)
            {
                push_unique_sms(anchors, base, base.max_num_sms);
                if (base.total_sms > 0 && base.max_num_sms > base.total_sms)
                    push_unique_sms(anchors, base, base.total_sms);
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

        int p1_rounds = thrash_plan.active() ? MIN(4, max_rounds) : MIN(3, max_rounds);
        measure_stage(anchors, kernel_args, smem, stream, p1_rounds, repeats, anchors.size(), start, end, thrash_plan, true);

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
            measure_stage(candidates, kernel_args, smem, stream, MIN(4, max_rounds), repeats, (size_t) max_cands, start, end, thrash_plan, !probed);
            probed = true;
        }
        if (candidates.size() > 2 && max_cands > 2)
        {
            measure_stage(candidates, kernel_args, smem, stream, MIN(6, max_rounds), repeats, 2, start, end, thrash_plan, !probed);
            probed = true;
        }
        if (candidates.size() > 1)
        {
            measure_stage(candidates, kernel_args, smem, stream, MIN(12, max_rounds), repeats, 1, start, end, thrash_plan, !probed);
            probed = true;
        }
    }

    cuda_check(cudaEventDestroy(start));
    cuda_check(cudaEventDestroy(end));

    const ExpandedCandidate& best = candidates[0];
    return { best.kernel, best.block_dim, best.num_sms, best.concurrency, best.tag, best.smem, best.non_coop, best.is_rtc };
}

}  // namespace

void* CoopAutotuneLaunch::graph_handle() const
{
    return is_rtc ? static_cast<const RTCKernel*>(kernel)->handle() : kernel;
}

void CoopKernelAutotuner::register_ro_tensor(const at::Tensor& tensor)
{
    if (!tensor.defined() || !tensor.is_cuda() || !tensor.is_contiguous()) return;
    size_t nb = (size_t) tensor.nbytes();
    if (nb < (1ull << 20)) return;
    int device = tensor.get_device();
    if (device < 0 || device >= MAX_DEVICES) return;

    c10::TensorImpl* raw = tensor.unsafeGetTensorImpl();
    std::lock_guard<std::mutex> lock(ro_pool_mutex);
    auto& pool = ro_pool[device];

    constexpr size_t MAX_POOL = 64;
    constexpr size_t POOL_ENOUGH_BYTES = 512ull * 1024 * 1024;

    size_t write_idx = 0;
    size_t live_bytes = 0;
    size_t smallest_idx = 0;
    size_t smallest_bytes = SIZE_MAX;
    bool already = false;

    for (size_t i = 0; i < pool.size(); ++i)
    {
        auto impl = pool[i].lock();
        if (!impl) continue;
        if (impl.get() == raw) already = true;
        size_t ib = (size_t) impl->numel() * impl->itemsize();
        live_bytes += ib;
        if (ib < smallest_bytes)
        {
            smallest_bytes = ib;
            smallest_idx = write_idx;
        }
        pool[write_idx++] = pool[i];
    }
    pool.erase(pool.begin() + write_idx, pool.end());

    if (already) return;
    if (pool.size() < MAX_POOL)
    {
        pool.emplace_back(tensor.getIntrusivePtr());
    }
    else if (live_bytes < POOL_ENOUGH_BYTES && nb > smallest_bytes)
    {
        pool[smallest_idx] = c10::weak_intrusive_ptr<c10::TensorImpl>(tensor.getIntrusivePtr());
    }
}

// The attribute is a single value per kernel and the last write wins, while one kernel can launch with
// different requests (ROCm sizes the request per call, exl3_gemm.cu). The limit is only ever raised, so
// every size a kernel has launched with stays valid, also for launches replayed from a graph
void CoopKernelAutotuner::raise_smem_limit(void* kernel, size_t smem, bool is_rtc)
{
    if (smem == 0) return;

    if (is_rtc)
    {
        static_cast<const RTCKernel*>(kernel)->set_max_dynamic_smem(smem);
        return;
    }

    int device;
    cuda_check(cudaGetDevice(&device));

    auto key = std::make_pair(device, kernel);
    auto it = smem_limit.find(key);
    bool first = (it == smem_limit.end());
    if (!first && smem <= it->second) return;

    cuda_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
#if !defined(USE_ROCM)
    if (first)
    {
        // Match the shared-memory carveout across Marlin, Split-K, and GEMV kernels so
        // interleaving them in a CUDA graph does not trigger SM carveout reconfigurations.
        cuda_check(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    }
#endif
    smem_limit[key] = smem;
}

bool CoopKernelAutotuner::lookup_locked
(
    uint64_t hash,
    CoopAutotuneLaunch* out_launch_config
)
{
    hash = salt_hash(hash);
    auto lookup = launch_cache.find(hash);
    if (lookup == launch_cache.end()) return false;
    if (out_launch_config) *out_launch_config = lookup->second;
    return true;
}

void CoopKernelAutotuner::launch_selected
(
    const CoopAutotuneLaunch& launch_config,
    void** kernel_args,
    size_t smem,
    cudaStream_t stream
)
{
    size_t csmem = launch_config.smem >= 0 ? (size_t) launch_config.smem : smem;
    raise_smem_limit(launch_config.kernel, csmem, launch_config.is_rtc);
    cuda_check(launch_autotune_kernel
    (
        launch_config.kernel,
        launch_config.num_sms,
        launch_config.concurrency,
        launch_config.block_dim,
        kernel_args,
        csmem,
        launch_config.non_coop,
        launch_config.is_rtc,
        stream
    ));
}

CoopAutotuneLaunch CoopKernelAutotuner::select
(
    uint64_t hash,
    const std::vector<CoopAutotuneCandidate>& candidates,
    void** kernel_args,
    size_t smem,
    cudaStream_t stream,
    size_t numel_B,
    const void* exclude_ptr,
    size_t exclude_bytes,
    const void* warm_ptr,
    size_t warm_bytes
)
{
    CoopAutotuneLaunch launch_config;
    uint64_t salted_hash = salt_hash(hash);

    if (lookup_locked(hash, &launch_config))
        return launch_config;

    if (launch_from_disk_cache(salted_hash, candidates, &launch_config))
    {
        launch_cache[salted_hash] = launch_config;
        return launch_config;
    }

    {
        launch_config = tune(candidates, kernel_args, smem, stream, numel_B, exclude_ptr, exclude_bytes, warm_ptr, warm_bytes);
        auto inserted = launch_cache.emplace(salted_hash, launch_config);
        launch_config = inserted.first->second;
    }
    store_disk_cache(salted_hash, launch_config);
    return launch_config;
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
    if (!lookup_locked(hash, &launch_config)) return false;
    launch_selected(launch_config, kernel_args, smem, stream);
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
    size_t numel_B,
    const void* exclude_ptr,
    size_t exclude_bytes,
    const void* warm_ptr,
    size_t warm_bytes
)
{
    CoopAutotuneLaunch launch_config = select
    (
        hash, candidates, kernel_args, smem, stream, numel_B,
        exclude_ptr, exclude_bytes, warm_ptr, warm_bytes
    );
    launch_selected(launch_config, kernel_args, smem, stream);
    return launch_config;
}
