#include "stloader.h"
#include <iostream>
#include <thread>
#include <mutex>
#include <atomic>
#include <algorithm>
#include <condition_variable>
#include "gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include <Python.h>
#include "util.h"
#include "cuda_drv.h"
#include "stloader_cu.cuh"
#include <cerrno>
#include <cstring>

// A run is one contiguous file read covering one or more jobs. Small gaps between jobs (tensors
// in the same region that load elsewhere, e.g. to a different device) are read through and
// discarded rather than breaking the run: a few KB of dead read is much cheaper than losing
// sequential access. Batches with cross-tensor parallelism (deferred loads) use slot-size runs;
// single-tensor reads use smaller runs so one tensor still spreads across all workers.
#define STLOADER_MAX_MERGE_GAP (512*1024)
#define STLOADER_DIRECT_RUN (1024*1024)

struct LoadRun
{
    size_t first_job;
    size_t num_jobs;
    size_t file_base;
    size_t span;
};

// ---------------------------------------------------------------------------------------------
// Shared state for the persistent CUDA load pool. The engine mutex serializes engine calls (the
// pinned pool is not partitionable between callers, and concurrent loads would just thrash the
// disk anyway), so the per-batch globals below are only ever owned by one call at a time.
// Workers are spawned once and kept (detached) for the process lifetime; each keeps its slot
// ring state, streams and events across batches, avoiding thread spawn/join and stream/event
// churn per call.

// The sync primitives are deliberately leaked: detached workers wait on them for the process
// lifetime, and destroying a condition variable with waiters at static-destruction time
// deadlocks process exit
static std::mutex& engine_mutex = *(new std::mutex());

// Pinned staging pool: STLOADER_THREADS rings of STLOADER_SLOTS_PER_THREAD slots. Allocated
// lazily on first CUDA load, freed when file handles are closed (workers are idle then).
static uint8_t* pinned_pool = nullptr;

static std::mutex& pool_mtx = *(new std::mutex());
static std::condition_variable& pool_cv_work = *(new std::condition_variable());
static std::condition_variable& pool_cv_done = *(new std::condition_variable());
static bool pool_started = false;
static uint64_t pool_generation = 0;
static int pool_workers_done = 0;

// Per-batch state, owned by the engine call
static const std::vector<TensorLoadJob>* batch_jobs = nullptr;
static const std::vector<LoadRun>* batch_runs = nullptr;
static std::atomic<size_t> batch_next_run;
static std::atomic<bool> batch_failed;
static std::mutex& batch_err_mtx = *(new std::mutex());
static std::string& batch_err = *(new std::string());

static void batch_fail(std::string msg)
{
    std::lock_guard<std::mutex> lock(batch_err_mtx);
    if (batch_err.empty()) batch_err = std::move(msg);
    batch_failed.store(true, std::memory_order_release);
}

// Read a contiguous file range into buf with the platform's positioned-read primitive. Short reads
// are legal (interrupted or networked I/O can return less than asked for) and are retried, so only
// a hard error or a genuine end of file fails the read. Returns false on failure, setting either
// errnum or eof; a truncated file or an out-of-range header offset lands on eof, which would
// otherwise surface as a read error with a stale (often zero) errno.
static bool read_range(FILE* file, size_t file_offset, size_t bytesize, uint8_t* buf, int& errnum, bool& eof)
{
    errnum = 0;
    eof = false;
    size_t done = 0;

    while (done < bytesize)
    {
        size_t got;

        #ifdef __linux__
            ssize_t br = pread(fileno(file), buf + done, bytesize - done, (off_t) (file_offset + done));
            if (br < 0)
            {
                if (errno == EINTR) continue;
                errnum = errno;
                return false;
            }
            got = (size_t) br;
        #else
            if (_fseeki64(file, static_cast<__int64>(file_offset + done), SEEK_SET))
            {
                errnum = errno;
                return false;
            }
            got = fread(buf + done, 1, bytesize - done, file);
            if (got == 0 && ferror(file))
            {
                errnum = errno;
                return false;
            }
        #endif

        if (got == 0)
        {
            eof = true;
            return false;
        }

        done += got;
    }

    return true;
}

// Message for a failed read_range(), distinguishing a real I/O error from a range that runs past
// the end of the file
static std::string read_error(size_t file_offset, size_t bytesize, int errnum, bool eof)
{
    if (eof)
        return "stloader: unexpected end of file reading " + std::to_string(bytesize) +
               " bytes at offset " + std::to_string(file_offset) +
               " (file is truncated, or header offsets are out of range)";
    return std::string("stloader: error reading file: ") + std::strerror(errnum) +
           " (errno=" + std::to_string(errnum) + ")";
}

// First error out of a set of CPU read workers, kept whole rather than reduced to an errno so the
// offset and EOF context survive the thread that produced it
struct ReadError
{
    std::mutex mtx;
    std::atomic<bool> failed { false };
    std::string msg;

    void set(std::string m)
    {
        std::lock_guard<std::mutex> lock(mtx);
        if (msg.empty()) msg = std::move(m);
        failed.store(true, std::memory_order_release);
    }

    bool is_failed() const { return failed.load(std::memory_order_acquire); }
};

// Jobs carry a raw destination pointer and are indexed per worker into their handle vector, so
// both have to be sound before any worker touches them. Called with the GIL held, before the
// engine starts, since the workers themselves must not throw.
static void validate_jobs(std::vector<TensorLoadJob> const& jobs)
{
    for (size_t i = 0; i < jobs.size(); ++i)
    {
        const TensorLoadJob& job = jobs[i];
        TORCH_CHECK(
            job.handles.size() >= (size_t) STLOADER_THREADS,
            "stloader: job ", i, " has ", job.handles.size(), " file handles, need ", STLOADER_THREADS
        );
        TORCH_CHECK(
            job.bytesize <= job.dest_size,
            "stloader: job ", i, " would write ", job.bytesize, " bytes to a destination of ",
            job.dest_size, " bytes"
        );
        TORCH_CHECK(
            job.destination || !job.bytesize,
            "stloader: job ", i, " has null destination"
        );
        TORCH_CHECK(
            !job.bf16_to_fp16 || job.bytesize % 2 == 0,
            "stloader: job ", i, " converts bf16 but has odd length ", job.bytesize
        );
    }
}

// Worker loop: cycle through the thread's ring of pinned slots. Wait on the slot's event (only
// that slot's copy, not the whole device), read up to a slot's worth of adjacent jobs in one
// pread/fread, issue async H2D copies and any bf16 conversions on the worker's own non-blocking
// stream, record the slot event, move on. The next read overlaps the previous slots' copies.
// Each worker drains its streams before reporting done, so batch completion implies all copies
// have landed.
static void pool_worker_main(int thread_idx)
{
    cudaEvent_t events[STLOADER_SLOTS_PER_THREAD] = {};
    int event_device[STLOADER_SLOTS_PER_THREAD] = {};
    bool pending[STLOADER_SLOTS_PER_THREAD] = {};
    std::vector<std::pair<int, cudaStream_t>> streams;
    int cur_slot = 0;
    int cur_device = -1;
    uint64_t seen_generation = 0;

    while (true)
    {
        const std::vector<TensorLoadJob>* jobs;
        const std::vector<LoadRun>* runs;
        {
            std::unique_lock<std::mutex> lock(pool_mtx);
            pool_cv_work.wait(lock, [&] { return pool_generation != seen_generation; });
            seen_generation = pool_generation;
            jobs = batch_jobs;
            runs = batch_runs;
        }

        uint8_t* ring = pinned_pool + (size_t) thread_idx * STLOADER_SLOTS_PER_THREAD * STLOADER_SLOT_SIZE;

        // The drain loop below leaves the thread's current device on the last synced stream's
        // device without updating the tracker, so it cannot be trusted across batches. Force the
        // first run of each batch to set the device, keeping tracker and context in sync inside
        // the loop (events are created on the current device but tagged with the tracker)
        cur_device = -1;

        size_t run_i;
        while (!batch_failed.load(std::memory_order_acquire) && (run_i = batch_next_run.fetch_add(1)) < runs->size())
        {
            const LoadRun& run = (*runs)[run_i];
            const TensorLoadJob& job0 = (*jobs)[run.first_job];
            uint8_t* buf = ring + (size_t) cur_slot * STLOADER_SLOT_SIZE;

            // The slot's previous copy must land before the buffer is overwritten
            if (pending[cur_slot])
            {
#if defined(USE_ROCM)
                cudaError_t cr = cudaEventSynchronize(events[cur_slot]);
                if (cr != cudaSuccess) { batch_fail(std::string("stloader: event sync failed: ") + cudaGetErrorString(cr)); break; }
#else
                CUresult r = CudaDrv::instance().event_synchronize((CUevent) events[cur_slot]);
                if (r != CUDA_SUCCESS) { batch_fail(std::string("stloader: event sync failed: ") + exl3_drv_error_string(r)); break; }
#endif
                pending[cur_slot] = false;
            }

            FILE* file = reinterpret_cast<FILE*>(job0.handles[thread_idx]);
            int errnum = 0;
            bool eof = false;
            if (!read_range(file, run.file_base, run.span, buf, errnum, eof))
            {
                batch_fail(read_error(run.file_base, run.span, errnum, eof));
                break;
            }

            if (job0.device_id != cur_device)
            {
                std::string serr;
                if (!exl3_gpu_set_device(job0.device_id, &serr)) { batch_fail("stloader: set_device failed: " + serr); break; }
                cur_device = job0.device_id;
            }

            cudaStream_t stream = nullptr;
            for (auto& p : streams)
                if (p.first == cur_device) { stream = p.second; break; }
            if (!stream)
            {
#if defined(USE_ROCM)
                cudaError_t cr = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
                if (cr != cudaSuccess) { batch_fail(std::string("stloader: stream create failed: ") + cudaGetErrorString(cr)); break; }
#else
                CUstream s = nullptr;
                CUresult r = CudaDrv::instance().stream_create(&s, CU_STREAM_NON_BLOCKING);
                if (r != CUDA_SUCCESS) { batch_fail(std::string("stloader: stream create failed: ") + exl3_drv_error_string(r)); break; }
                stream = (cudaStream_t) s;
#endif
                streams.push_back({cur_device, stream});
            }

            for (size_t ji = run.first_job; ji < run.first_job + run.num_jobs; ++ji)
            {
                const TensorLoadJob& job = (*jobs)[ji];
#if defined(USE_ROCM)
                cudaError_t cr = cudaMemcpyAsync
                (
                    reinterpret_cast<void*>(job.destination),
                    buf + (job.file_offset - run.file_base),
                    job.bytesize,
                    cudaMemcpyHostToDevice,
                    stream
                );
                if (cr == cudaSuccess && job.bf16_to_fp16)
                    cr = inplace_bf16_to_fp16_cuda(reinterpret_cast<void*>(job.destination), job.bytesize / 2, stream);
                if (cr != cudaSuccess)
                {
                    batch_fail(std::string("stloader: H2D copy failed: ") + cudaGetErrorString(cr));
                    break;
                }
#else
                CUresult r = job.bytesize ? CudaDrv::instance().memcpy_htod_async
                (
                    static_cast<CUdeviceptr>(job.destination),
                    buf + (job.file_offset - run.file_base),
                    job.bytesize,
                    (CUstream) stream
                ) : CUDA_SUCCESS;
                if (r != CUDA_SUCCESS)
                {
                    batch_fail(std::string("stloader: H2D copy failed: ") + exl3_drv_error_string(r));
                    break;
                }
                if (job.bf16_to_fp16)
                {
                    cudaError_t cr = inplace_bf16_to_fp16_cuda(reinterpret_cast<void*>(job.destination), job.bytesize / 2, stream);
                    if (cr != cudaSuccess)
                    {
                        batch_fail("stloader: bf16_to_fp16 launch failed");
                        break;
                    }
                }
#endif
            }
            if (batch_failed.load(std::memory_order_acquire)) break;

            // Events are device-bound: recreate on device change (in practice a batch stays on
            // one device)
            if (events[cur_slot] && event_device[cur_slot] != cur_device)
            {
                exl3_gpu_event_destroy(events[cur_slot]);
                events[cur_slot] = nullptr;
            }
            if (!events[cur_slot])
            {
#if defined(USE_ROCM)
                cudaError_t cr = cudaEventCreateWithFlags(&events[cur_slot], cudaEventDisableTiming);
                if (cr != cudaSuccess) { batch_fail(std::string("stloader: event create failed: ") + cudaGetErrorString(cr)); break; }
#else
                CUevent ev = nullptr;
                CUresult r = CudaDrv::instance().event_create(&ev, CU_EVENT_DISABLE_TIMING);
                if (r != CUDA_SUCCESS) { batch_fail(std::string("stloader: event create failed: ") + exl3_drv_error_string(r)); break; }
                events[cur_slot] = (cudaEvent_t) ev;
#endif
                event_device[cur_slot] = cur_device;
            }
#if defined(USE_ROCM)
            cudaError_t cr = cudaEventRecord(events[cur_slot], stream);
            if (cr != cudaSuccess)
            {
                int actual_dev = exl3_gpu_current_device();
                batch_fail(std::string("stloader: event record failed: ") + cudaGetErrorString(cr) +
                    " (cur_device=" + std::to_string(cur_device) +
                    " actual=" + std::to_string(actual_dev) +
                    " event_device=" + std::to_string(event_device[cur_slot]) +
                    " job_device=" + std::to_string(job0.device_id) +
                    " slot=" + std::to_string(cur_slot) + ")");
                break;
            }
#else
            CUresult r = CudaDrv::instance().event_record((CUevent) events[cur_slot], (CUstream) stream);
            if (r != CUDA_SUCCESS)
            {
                int actual_dev = exl3_gpu_current_device();
                batch_fail(std::string("stloader: event record failed: ") + exl3_drv_error_string(r) +
                    " (cur_device=" + std::to_string(cur_device) +
                    " actual=" + std::to_string(actual_dev) +
                    " event_device=" + std::to_string(event_device[cur_slot]) +
                    " job_device=" + std::to_string(job0.device_id) +
                    " slot=" + std::to_string(cur_slot) + ")");
                break;
            }
#endif
            pending[cur_slot] = true;
            cur_slot = (cur_slot + 1) % STLOADER_SLOTS_PER_THREAD;
        }

        // Drain this worker's outstanding copies and conversions before reporting done
        for (auto& p : streams)
        {
            std::string serr;
            if (!exl3_gpu_set_device(p.first, &serr)) { batch_fail("stloader: set_device failed: " + serr); continue; }
#if defined(USE_ROCM)
            cudaError_t cr = cudaStreamSynchronize(p.second);
            if (cr != cudaSuccess)
                batch_fail(std::string("stloader: stream sync failed: ") + cudaGetErrorString(cr));
#else
            CUresult r = CudaDrv::instance().stream_synchronize((CUstream) p.second);
            if (r != CUDA_SUCCESS)
                batch_fail(std::string("stloader: stream sync failed: ") + exl3_drv_error_string(r));
#endif
        }
        for (int i = 0; i < STLOADER_SLOTS_PER_THREAD; ++i)
            pending[i] = false;

        {
            std::lock_guard<std::mutex> lock(pool_mtx);
            pool_workers_done++;
        }
        pool_cv_done.notify_all();
    }
}

// Core CUDA load engine. Jobs must arrive sorted by file offset (per file) so adjacent tensors
// and chunks of split tensors coalesce into single reads of up to max_run_bytes.
//
// Runs without the GIL and must not throw: returns an error message, empty on success.
static std::string stloader_cuda_engine(std::vector<TensorLoadJob> const& jobs, size_t max_run_bytes)
{
    std::lock_guard<std::mutex> guard(engine_mutex);

    if (jobs.empty())
        return "";

    if (max_run_bytes > STLOADER_SLOT_SIZE)
        max_run_bytes = STLOADER_SLOT_SIZE;

    if (!pinned_pool)
    {
        size_t pool_bytes = (size_t) STLOADER_THREADS * STLOADER_SLOTS_PER_THREAD * STLOADER_SLOT_SIZE;
#if defined(USE_ROCM)
        cudaError_t cr = cudaMallocHost((void**) &pinned_pool, pool_bytes);
        if (cr != cudaSuccess)
        {
            pinned_pool = nullptr;
            return std::string("stloader: failed to allocate pinned pool: ") + cudaGetErrorString(cr);
        }
#else
        exl3_gpu_ensure_context();
        CUresult r = CudaDrv::instance().mem_alloc_host((void**) &pinned_pool, pool_bytes);
        if (r != CUDA_SUCCESS)
        {
            pinned_pool = nullptr;
            return std::string("stloader: failed to allocate pinned pool: ") + exl3_drv_error_string(r);
        }
#endif
    }

    // Coalesce jobs into runs
    std::vector<LoadRun> runs;
    for (size_t i = 0; i < jobs.size(); ++i)
    {
        const TensorLoadJob& job = jobs[i];
        if (job.bytesize > STLOADER_SLOT_SIZE)
            return "stloader: job larger than staging slot";
        bool merge = false;
        if (!runs.empty())
        {
            const TensorLoadJob& prev = jobs[i - 1];
            const LoadRun& r = runs.back();
            size_t prev_end = prev.file_offset + prev.bytesize;
            merge = prev.handles[0] == job.handles[0]
                && prev.device_id == job.device_id
                && job.file_offset >= prev_end
                && job.file_offset - prev_end <= STLOADER_MAX_MERGE_GAP
                && job.file_offset + job.bytesize - r.file_base <= max_run_bytes;
        }
        if (merge)
        {
            LoadRun& r = runs.back();
            r.num_jobs++;
            r.span = job.file_offset + job.bytesize - r.file_base;
        }
        else runs.push_back({i, 1, job.file_offset, job.bytesize});
    }

    if (getenv("EXL3_STLOADER_DEBUG"))
    {
        size_t bytes = 0, span = 0;
        for (const TensorLoadJob& job : jobs) bytes += job.bytesize;
        for (auto& r : runs) span += r.span;
        fprintf(stderr, "stloader: %zu jobs -> %zu runs, %zu bytes read for %zu wanted (%.2f%% amplification)\n",
                jobs.size(), runs.size(), span, bytes, 100.0 * (double)(span - bytes) / (double)bytes);
    }

    // Destination tensors were allocated stream-ordered by the caller's framework; sync each
    // involved device once so they are safe to write from the loader's own streams
    int restore_device = exl3_gpu_current_device();
    std::vector<int> devices;
    for (const TensorLoadJob& job : jobs)
        if (std::find(devices.begin(), devices.end(), job.device_id) == devices.end())
            devices.push_back(job.device_id);
    for (int dev : devices)
    {
        std::string serr;
        if (!exl3_gpu_set_device(dev, &serr))
        {
            (void) exl3_gpu_set_device(restore_device);
            return "stloader: set_device failed: " + serr;
        }
#if defined(USE_ROCM)
        cudaError_t cr = cudaDeviceSynchronize();
        if (cr != cudaSuccess)
        {
            (void) exl3_gpu_set_device(restore_device);
            return std::string("stloader: device sync failed: ") + cudaGetErrorString(cr);
        }
#else
        CUresult r = CudaDrv::instance().ctx_synchronize();
        if (r != CUDA_SUCCESS)
        {
            (void) exl3_gpu_set_device(restore_device);
            return std::string("stloader: device sync failed: ") + exl3_drv_error_string(r);
        }
#endif
    }
    (void) exl3_gpu_set_device(restore_device);

    // Reset batch state and wake the pool
    batch_failed.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(batch_err_mtx);
        batch_err.clear();
    }
    batch_next_run.store(0, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(pool_mtx);
        batch_jobs = &jobs;
        batch_runs = &runs;
        pool_workers_done = 0;
        if (!pool_started)
        {
            for (int i = 0; i < STLOADER_THREADS; ++i)
                std::thread(pool_worker_main, i).detach();
            pool_started = true;
        }
        pool_generation++;
    }
    pool_cv_work.notify_all();

    // Wait for all workers to finish and drain
    {
        std::unique_lock<std::mutex> lock(pool_mtx);
        pool_cv_done.wait(lock, [] { return pool_workers_done == STLOADER_THREADS; });
    }

    if (batch_failed.load(std::memory_order_acquire))
    {
        std::lock_guard<std::mutex> lock(batch_err_mtx);
        return batch_err.empty() ? "stloader: unknown error" : batch_err;
    }
    return "";
}

void stloader_read
(
    std::vector<uintptr_t> handles,
    size_t offset,
    size_t size,
    at::Tensor target
)
{
    at::Device device = target.device();
    TORCH_CHECK(target.is_contiguous(), "target must be contiguous");
    TORCH_CHECK(target.nbytes() >= size, "target too small for requested read");

    // Handles are indexed per worker, one open FILE* each
    TORCH_CHECK(
        handles.size() >= (size_t) STLOADER_THREADS,
        "stloader: got ", handles.size(), " file handles, need ", STLOADER_THREADS
    );

    // CUDA target: chunk into jobs and run through the pinned-ring engine. Runs are capped
    // below slot size here so a single medium-size tensor still spreads across the worker pool
    if (!device.is_cpu())
    {
        std::vector<TensorLoadJob> jobs;
        uint8_t* dst = (uint8_t*) target.data_ptr();
        for (size_t pos = 0; pos < size; pos += STLOADER_DIRECT_RUN)
        {
            size_t chunk = std::min((size_t) STLOADER_DIRECT_RUN, size - pos);
            jobs.push_back(TensorLoadJob
            {
                handles,
                offset + pos,
                chunk,
                reinterpret_cast<uintptr_t>(dst + pos),
                target.nbytes() - pos,
                false,
                false,
                true,
                (int) device.index()
            });
        }
        std::string err;
        Py_BEGIN_ALLOW_THREADS
        err = stloader_cuda_engine(jobs, STLOADER_DIRECT_RUN);
        Py_END_ALLOW_THREADS
        TORCH_CHECK(err.empty(), err);
        return;
    }

    // CPU target: threaded strided reads directly into the destination buffer
    uint8_t* load_buffer = (uint8_t*) target.data_ptr();

    ReadError error;

    Py_BEGIN_ALLOW_THREADS

    auto load_worker = [&] (size_t pos_a, int thread_idx)
    {
        FILE* file = reinterpret_cast<FILE*>(handles[thread_idx]);

        while (pos_a < size && !error.is_failed())
        {
            size_t pos_b = pos_a + STLOADER_BLOCK_SIZE;
            if (pos_b > size) pos_b = size;

            int errnum = 0;
            bool eof = false;
            if (!read_range(file, offset + pos_a, pos_b - pos_a, load_buffer + pos_a, errnum, eof))
            {
                error.set(read_error(offset + pos_a, pos_b - pos_a, errnum, eof));
                return;
            }

            pos_a += STLOADER_THREADS * STLOADER_BLOCK_SIZE;
        }
    };

    std::vector<std::thread> threads;
    for (size_t i = 0; i < STLOADER_THREADS && i * STLOADER_BLOCK_SIZE < size; ++i)
        threads.emplace_back(load_worker, i * STLOADER_BLOCK_SIZE, i);
    for (auto& thread : threads)
        thread.join();

    Py_END_ALLOW_THREADS

    TORCH_CHECK(!error.is_failed(), error.msg);
}

// One stream per worker thread, since the workers seek and fread concurrently. On Linux the
// reads are positional (pread on the descriptor, no stream state touched), so a single open
// stream serves every worker and the vector repeats it: a checkpoint sharded into hundreds of
// files would otherwise exhaust the default descriptor limit through the per-thread copies
std::vector<uintptr_t> stloader_open_file(const char* filename)
{
    std::vector<uintptr_t> handles;
    #ifdef __linux__
        const int streams = 1;
    #else
        const int streams = STLOADER_THREADS;
    #endif
    for (int i = 0; i < STLOADER_THREADS; ++i)
    {
        if (i >= streams)
        {
            handles.push_back(handles[0]);
            continue;
        }
        FILE* file = fopen(filename, "rb");
        if (!file)
        {
            int errnum = errno;
            TORCH_CHECK(
                false, " ## Error opening file '", filename, "': ",
                std::strerror(errnum), " (errno=", errnum, ")"
            );
        }
        handles.push_back(reinterpret_cast<uintptr_t>(file));
    }
    return handles;
}

void stloader_close_file(std::vector<uintptr_t> handles)
{
    for (size_t i = 0; i < handles.size(); ++i)
    {
        if (i > 0 && handles[i] == handles[0]) continue;   // shared stream, closed once
        FILE* file = reinterpret_cast<FILE*>(handles[i]);
        fclose(file);
    }

    // Workers are idle between engine calls, so the staging pool can be released here; it is
    // re-allocated lazily by the next CUDA load
    std::lock_guard<std::mutex> guard(engine_mutex);
    if (pinned_pool)
    {
#if defined(USE_ROCM)
        cudaFreeHost(pinned_pool);
#else
        (void) CudaDrv::instance().mem_free_host(pinned_pool);
#endif
        pinned_pool = nullptr;
    }
}

void stloader_deferred_cpu(std::vector<TensorLoadJob> const& jobs)
{
    validate_jobs(jobs);

    ReadError error;

    Py_BEGIN_ALLOW_THREADS

    auto load_worker = [&] (int base_index)
    {
        size_t index = base_index;
        while (index < jobs.size() && !error.is_failed())
        {
            TensorLoadJob const& job = jobs[index];
            FILE* file = reinterpret_cast<FILE*>(job.handles[base_index]);
            uint8_t* dest = reinterpret_cast<uint8_t*>(job.destination);

            int errnum = 0;
            bool eof = false;
            if (!read_range(file, job.file_offset, job.bytesize, dest, errnum, eof))
            {
                error.set(read_error(job.file_offset, job.bytesize, errnum, eof));
                return;
            }

            if (job.bf16_to_fp16)
                inplace_bf16_to_fp16_cpu(dest, job.bytesize / 2);

            index += STLOADER_THREADS;
        }
    };

    std::vector<std::thread> threads;
    for (int i = 0; i < STLOADER_THREADS && (size_t) i < jobs.size(); ++i)
        threads.emplace_back(load_worker, i);
    for (auto& thread : threads)
        thread.join();

    Py_END_ALLOW_THREADS

    TORCH_CHECK(!error.is_failed(), error.msg);
}

// Batch front end: the caller describes a whole deferred pass as one int64 tensor, one row per
// tensor (layout in stloader.h), instead of one Python-constructed TensorLoadJob per chunk. Rows
// are taken in order (the caller sorts them by file and offset so adjacent reads coalesce), split
// into jobs of at most max_chunk_size bytes, and handed to the CPU and CUDA engines, host
// destinations first.
void stloader_deferred_batch
(
    std::vector<std::vector<uintptr_t>> const& file_handles,
    at::Tensor const& loads,
    size_t max_chunk_size
)
{
    TORCH_CHECK(loads.device().is_cpu() && loads.scalar_type() == at::kLong && loads.dim() == 2 &&
                loads.size(1) == STLOADER_NUM_COLS && loads.is_contiguous(),
                "stloader: loads must be a contiguous int64 CPU tensor of shape (n, ", (int) STLOADER_NUM_COLS, ")");
    TORCH_CHECK(max_chunk_size > 0, "stloader: max_chunk_size must be positive");

    const int64_t num_rows = loads.size(0);
    const int64_t* row = loads.data_ptr<int64_t>();
    std::vector<TensorLoadJob> cpu_jobs;
    std::vector<TensorLoadJob> cuda_jobs;

    for (int64_t i = 0; i < num_rows; ++i, row += STLOADER_NUM_COLS)
    {
        const int64_t file_idx = row[STLOADER_COL_FILE];
        TORCH_CHECK(file_idx >= 0 && file_idx < (int64_t) file_handles.size(),
                    "stloader: load ", i, " has file index ", file_idx, " out of range");
        TORCH_CHECK(row[STLOADER_COL_OFFSET] >= 0 && row[STLOADER_COL_SIZE] >= 0 && row[STLOADER_COL_DEST_SIZE] >= 0,
                    "stloader: load ", i, " has a negative offset or size");

        size_t file_offset = (size_t) row[STLOADER_COL_OFFSET];
        size_t bytesize = (size_t) row[STLOADER_COL_SIZE];
        uintptr_t dest = (uintptr_t) row[STLOADER_COL_DEST];
        size_t dest_size = (size_t) row[STLOADER_COL_DEST_SIZE];
        const int64_t flags = row[STLOADER_COL_FLAGS];
        const bool bf16 = flags & STLOADER_FLAG_BF16_TO_FP16;
        const bool fp32 = flags & STLOADER_FLAG_FP32_TO_FP16;
        const bool cuda = flags & STLOADER_FLAG_CUDA;
        const int device = (int) row[STLOADER_COL_DEVICE];
        if (!bytesize) continue;

        // Checked per load here too (validate_jobs checks per job) so the error names the load
        TORCH_CHECK(bytesize <= dest_size, "stloader: load ", i, " of ", bytesize,
                    " bytes into a destination of ", dest_size, " bytes");

        std::vector<TensorLoadJob>& jobs = cuda ? cuda_jobs : cpu_jobs;
        const std::vector<uintptr_t>& handles = file_handles[file_idx];
        while (bytesize > max_chunk_size)
        {
            jobs.push_back({handles, file_offset, max_chunk_size, dest, dest_size, bf16, fp32, cuda, device});
            file_offset += max_chunk_size;
            dest += max_chunk_size;
            dest_size -= max_chunk_size;
            bytesize -= max_chunk_size;
        }
        jobs.push_back({handles, file_offset, bytesize, dest, dest_size, bf16, fp32, cuda, device});
    }

    if (!cpu_jobs.empty())
        stloader_deferred_cpu(cpu_jobs);
    if (!cuda_jobs.empty())
        stloader_deferred_cuda(cuda_jobs, max_chunk_size);
}

// TODO: GPUDirect option
void stloader_deferred_cuda(std::vector<TensorLoadJob> const& jobs, size_t max_chunk_size)
{
    TORCH_CHECK(max_chunk_size <= STLOADER_SLOT_SIZE, "stloader: max_chunk_size exceeds staging slot size");

    // Chunk boundaries must not split a bf16 element, since conversion runs per job over
    // bytesize/2 elements (see the static_asserts in stloader.h)
    TORCH_CHECK(max_chunk_size % 2 == 0, "stloader: max_chunk_size must be even");

    validate_jobs(jobs);

    std::string err;
    Py_BEGIN_ALLOW_THREADS
    err = stloader_cuda_engine(jobs, STLOADER_SLOT_SIZE);
    Py_END_ALLOW_THREADS
    TORCH_CHECK(err.empty(), err);
}
