#include <cuda_fp16.h>
#include "all_reduce.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "context.cuh"
#include "timeout.cuh"
#include "ll.cuh"
#include "barrier_inner.cuh"
#include <thread>
#include <cstring>
#include <chrono>
#include "../avx2_target.h"
#include "all_reduce_cpu_avx2.h"

#ifndef __linux__
#include <intrin.h>
#endif

// Schedule CPU reduce job. Called by master device proces in all_reduce_cpu and assumes all
// CUDA streams have kernels scheduled at the same time
void push_reduce_job
(
    PGContext* ctx,
    size_t data_size,
    uint32_t device_mask,
    uint32_t wire_dtype
)
{
    atomic_ref<uint32_t> tail_(&ctx->reduce_jobs_tail);
    atomic_ref<uint32_t> head_(&ctx->reduce_jobs_head);
    uint32_t tail = tail_.load_acquire();
    uint32_t next = (tail + 1) % MAX_REDUCE_JOBS;
    TORCH_CHECK(next != head_.load_acquire(), "push_reduce_job: CPU reduce job queue is full");
    ctx->reduce_jobs[tail] = ReduceJob{ data_size, device_mask, wire_dtype };
    tail_.store_release(next);
}


// Mark the end of the CPU reduce job queue. CPU process will sit in spin loop processing
// reductions until this is reached, after which the function returns. Scheduled once, at the
// end of a forward pass, by the master device process.
void push_reduce_job_end(PGContext* ctx)
{
    push_reduce_job(ctx, 0, 0, 0);
}


// Pop reduce job off the front of the queue, called by CPU reduce process
bool pop_reduce_job
(
    PGContext* ctx,
    ReduceJob& out
)
{
    atomic_ref<uint32_t> head_(&ctx->reduce_jobs_head);
    atomic_ref<uint32_t> tail_(&ctx->reduce_jobs_tail);
    uint32_t head = head_.load_relaxed();
    uint32_t tail = tail_.load_acquire();
    if (head == tail) return false;
    out = ctx->reduce_jobs[head];
    head_.store_release((head + 1) % MAX_REDUCE_JOBS);
    return true;
}


void perform_cpu_reduce
(
    PGContext* ctx,
    size_t data_size,
    uint32_t device_mask,
    uint32_t wire_dtype,
    uint8_t* shbuf_ptr,
    size_t shbuf_size
);


// Busy loop to process all incoming jobs until the end marker is reached. Called at the start
// of a forward pass by the CPU reduce process
void run_cpu_reduce_jobs
(
    uintptr_t ctx_ptr,
    uintptr_t shbuf,
    size_t shbuf_size
)
{
    enable_fast_fp();

    PGContext* ctx = (PGContext*) ctx_ptr;
    uint8_t* shbuf_ptr = (uint8_t*) shbuf;
    ReduceJob current_job;

    // The first job of a round can be a long time coming: a load that skipped the warmup compiles its
    // kernels inside the first forward pass, before any collective, and on ROCm that runs to minutes.
    // Later waits are bounded like the device-side collectives (SYNC_TIMEOUT), since by then a rank
    // that stops feeding jobs has stopped for good
    const auto first_wait = std::chrono::seconds(600);
    const auto in_pass_wait = std::chrono::seconds(SYNC_TIMEOUT * 45);
    bool first = true;

    while (true)
    {
        // The timeout bounds each wait for the next job, not the whole round, which may run for as long as the
        // forward pass that feeds it
        const auto deadline = std::chrono::steady_clock::now() + (first ? first_wait : in_pass_wait);

        // Wait for next job. Jobs are pushed just-in-time by the master's dispatch loop, so the
        // queue routinely runs dry for sub-layer stretches; any sleep here gates every GPU's
        // readback for the full sleep quantum (a 1 ms nap at this spot showed up as a slow first
        // reduce and inter-layer stutter). This process owns the -1 rank slot, so spin hard for
        // the in-pass case and drop to short naps only after ~1 ms without work
        int spins = 0;
        while (true)
        {
            if (pop_reduce_job(ctx, current_job))
            {
                first = false;
                break;
            }
            if (++spins < 65536)
            {
                #if defined(__aarch64__) || defined(__arm__)  // EXL3_AARCH64_PAUSE
                    asm volatile("yield" ::: "memory");
                #elif defined(__linux__)
                    __builtin_ia32_pause();
                #else
                    _mm_pause();
                #endif
                continue;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            if (std::chrono::steady_clock::now() > deadline)
            {
                // Past the deadline for the queue to build, something surely crashed
                printf(" ## CPU reduce wait timeout");
                TORCH_CHECK(false, "CPU reduce wait timeout");
            }
        }

        // No more work
        if (current_job.data_size == 0)
            return;

        // Next job ready
        perform_cpu_reduce
        (
            ctx,
            current_job.data_size,
            current_job.device_mask,
            current_job.wire_dtype,
            shbuf_ptr,
            shbuf_size
        );
    }
}


void end_cpu_reduce_jobs
(
    uintptr_t ctx_ptr
)
{
    PGContext* ctx = (PGContext*) ctx_ptr;
    push_reduce_job_end(ctx);
}

#define PARCK_MODE_FLOAT 0
#define PARCK_MODE_HALF 1
#define PARCK_MODE_BF16 2

// Wire pack/unpack helpers shared by the multi-chunk and single-chunk kernels
template <int dtype>
__device__ __forceinline__ void arc_wire_send(const uint8_t* src8, const uint8_t* src_end8, uint8_t* dst8,
                                              int lane, int stride)
{
    if constexpr (dtype == PARCK_MODE_FLOAT)
    {
        uint4* src = (uint4*) src8;
        uint4* src_end = (uint4*) src_end8;
        uint2* dst = (uint2*) dst8;
        while (src + lane < src_end)
        {
            // Round FP32 -> BF16 to nearest (see cooperative kernel)
            uint4 v = src[lane];
            uint2 pack
            {
                ((v.y + 0x8000u) & 0xffff0000u) | ((v.x + 0x8000u) >> 16),
                ((v.w + 0x8000u) & 0xffff0000u) | ((v.z + 0x8000u) >> 16)
            };
            dst[lane] = pack;
            src += stride;
            dst += stride;
        }
    }
    if constexpr (dtype == PARCK_MODE_BF16)
    {
        uint2* src = (uint2*) src8;
        uint2* src_end = (uint2*) src_end8;
        uint2* dst = (uint2*) dst8;
        while (src + lane < src_end)
        {
            dst[lane] = src[lane];
            src += stride;
            dst += stride;
        }
    }
    if constexpr (dtype == PARCK_MODE_HALF)
    {
        half4* src = (half4*) src8;
        half4* src_end = (half4*) src_end8;
        uint2* dst = (uint2*) dst8;
        while (src + lane < src_end)
        {
            half4 h = src[lane];
            float4 f{ __half2float(h.x.x), __half2float(h.x.y), __half2float(h.y.x), __half2float(h.y.y) };
            uint4 v{ __float_as_uint(f.x), __float_as_uint(f.y), __float_as_uint(f.z), __float_as_uint(f.w) };
            uint2 pack
            {
                ((v.y + 0x8000u) & 0xffff0000u) | ((v.x + 0x8000u) >> 16),
                ((v.w + 0x8000u) & 0xffff0000u) | ((v.z + 0x8000u) >> 16)
            };
            dst[lane] = pack;
            src += stride;
            dst += stride;
        }
    }
}

template <int dtype>
__device__ __forceinline__ void arc_wire_recv(const uint8_t* src8, uint8_t* dst8, const uint8_t* dst_end8,
                                              int lane, int stride)
{
    if constexpr (dtype == PARCK_MODE_FLOAT)
    {
        uint2* src = (uint2*) src8;
        uint4* dst = (uint4*) dst8;
        uint4* dst_end = (uint4*) dst_end8;
        while (dst + lane < dst_end)
        {
            uint2 pack = src[lane];
            uint4 v{ pack.x << 16, pack.x & 0xffff0000, pack.y << 16, pack.y & 0xffff0000 };
            dst[lane] = v;
            src += stride;
            dst += stride;
        }
    }
    if constexpr (dtype == PARCK_MODE_BF16)
    {
        uint2* src = (uint2*) src8;
        uint2* dst = (uint2*) dst8;
        uint2* dst_end = (uint2*) dst_end8;
        while (dst + lane < dst_end)
        {
            dst[lane] = src[lane];
            src += stride;
            dst += stride;
        }
    }
    if constexpr (dtype == PARCK_MODE_HALF)
    {
        uint2* src = (uint2*) src8;
        half4* dst = (half4*) dst8;
        half4* dst_end = (half4*) dst_end8;
        while (dst + lane < dst_end)
        {
            uint2 pack = src[lane];
            uint4 v{ pack.x << 16, pack.x & 0xffff0000, pack.y << 16, pack.y & 0xffff0000 };
            float4 f{ __uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w) };
            half4 h(__float2half_rn(f.x), __float2half_rn(f.y), __float2half_rn(f.z), __float2half_rn(f.w));
            dst[lane] = h;
            src += stride;
            dst += stride;
        }
    }
}

// Multi-chunk (bandwidth) reduce: CPUREDUCE_MB_BLOCKS blocks per direction, each owning a
// stripe of every chunk and its own stage flags. The cooperative launch is used ONLY for its
// co-residency guarantee -- there is no grid.sync: send and recv blocks free-run, elastically
// decoupled through value gates. Send blocks throttle on the CPU's release counter so they never
// overwrite a staging slot the CPU has not consumed; recv blocks gate each chunk on the CPU
// release; the CPU throttles on the recv-progress flags before reusing accumulator slots. One
// block per direction cannot saturate pinned reads (17/26 GB/s on PCIe4, 20/53 on PCIe5), and
// with no lockstep the CPU accumulate and both copy directions overlap fully.
template <int dtype>
__global__ __launch_bounds__(NUM_THREADS)
void pg_all_reduce_cpu_kernel
(
    PGContext* __restrict__ ctx,
    uint32_t device_mask,
    int this_device,
    int master_device,
    uint8_t* __restrict__ data_ptr,
    uint8_t* __restrict__ shbuf_ptr,
    size_t data_size,
    size_t shbuf_size,
    bool contributor,
    uint32_t* abort_flag
)
{
    // Indexing
    const uint32_t buf_slot_size = (shbuf_size / (MAX_DEVICES + 1) / 1024) * 1024;
    const uint32_t max_buf_stages = buf_slot_size / CPUREDUCE_CHUNK_SIZE;

    auto host_ptr = [&] (int device, uint32_t stage_idx)
    {
        return shbuf_ptr + buf_slot_size * device + (stage_idx % max_buf_stages) * CPUREDUCE_CHUNK_SIZE;
    };

    auto dev_ptr = [&] (uint32_t chunk_idx)
    {
        if constexpr (dtype == PARCK_MODE_FLOAT)
            return data_ptr + chunk_idx * CPUREDUCE_CHUNK_SIZE * 2;
        if constexpr (dtype == PARCK_MODE_HALF || dtype == PARCK_MODE_BF16)
            return data_ptr + chunk_idx * CPUREDUCE_CHUNK_SIZE;
    };
    uint8_t* data_end = data_ptr + data_size;

    auto dev_ptr_end = [&] (uint32_t chunk_idx)
    {
        if constexpr (dtype == PARCK_MODE_FLOAT)
            return MIN(data_ptr + (chunk_idx + 1) * CPUREDUCE_CHUNK_SIZE * 2, data_end);
        if constexpr (dtype == PARCK_MODE_HALF || dtype == PARCK_MODE_BF16)
            return MIN(data_ptr + (chunk_idx + 1) * CPUREDUCE_CHUNK_SIZE, data_end);
    };

    int t = threadIdx.x;
    bool send_dir = blockIdx.x < CPUREDUCE_MB_BLOCKS;
    int sub = blockIdx.x % CPUREDUCE_MB_BLOCKS;
    int lane = sub * NUM_THREADS + t;
    const int stride = CPUREDUCE_MB_BLOCKS * NUM_THREADS;

    int num_iter;
    if constexpr (dtype == PARCK_MODE_FLOAT)
        num_iter = CEIL_DIVIDE(data_size, CPUREDUCE_CHUNK_SIZE * 2);
    if constexpr (dtype == PARCK_MODE_HALF || dtype == PARCK_MODE_BF16)
        num_iter = CEIL_DIVIDE(data_size, CPUREDUCE_CHUNK_SIZE);

    // Block-uniform gate on the CPU release counter reaching `target` (plain >= like the rest of
    // the stage machinery; the sequence would need 2^31 chunks to wrap). The last observed value
    // is cached: when the CPU is ahead, most chunks pass with no pinned-memory read at all.
    // The fast-path test reads a per-thread copy of the cached value, refreshed only behind the
    // barrier, so every thread takes the same branch
    __shared__ bool s_wait_ok;
    __shared__ uint32_t s_cpu_seen;
    uint32_t cpu_seen = 0;
    auto wait_cpu = [&] (uint32_t target) -> bool
    {
        if (cpu_seen >= target) return true;
        if (t == 0)
        {
            s_wait_ok = true;
            uint64_t deadline = sync_deadline();
            uint64_t sleep = SYNC_MIN_SLEEP;
            while (true)
            {
                uint32_t ep = (uint32_t)ldg_acquire_sys_u32(&ctx->cpusum_stage_cpu);
                s_cpu_seen = ep;
                if (ep >= target) break;
                __nanosleep(sleep);
                if (sleep < SYNC_MAX_SLEEP) sleep <<= 1;
                else if (check_timeout(ctx, deadline, "pg_all_reduce_cpu_kernel"))
                {
                    *abort_flag = 1;
                    s_wait_ok = false;
                    break;
                }
            }
        }
        __syncthreads();
        cpu_seen = s_cpu_seen;
        return s_wait_ok;
    };

    if (send_dir)
    {
        // Send blocks: discover the stage from the per-device counter, stream-ordered behind any
        // previous reduce on this device
        __shared__ uint32_t cc;
        if (t == 0)
            cc = (uint32_t)ldg_acquire_sys_u32(ctx->cpusum_stage_device + this_device * REDUCE_STAGE_STRIDE);
        __syncthreads();
        uint32_t stage0 = cc & 0x7fffffffu;

        for (int i = 0; i < num_iter; ++i)
        {
            uint32_t stage = (stage0 + (uint32_t)i) & 0x7fffffffu;
            if (contributor)
            {
                // Ring throttle: the staging slot is free once the CPU has consumed the chunk
                // that used it last
                if (i >= (int)max_buf_stages)
                    if (!wait_cpu(((stage0 + (uint32_t)(i - max_buf_stages)) & 0x7fffffffu) + 1u)) break;
                arc_wire_send<dtype>(dev_ptr(i), dev_ptr_end(i), host_ptr(this_device, stage), lane, stride);
            }
            uint32_t next = (stage + 1u) & 0x7fffffffu;
            if (!contributor) next |= 0x80000000u;
            __syncthreads();
            if (t == 0)
            {
                // Per-block flag: PCIe posted-write ordering keeps this release behind the
                // block's own stripe writes; the CPU gates each chunk on all blocks' flags
                stg_release_sys_u32(
                    ctx->cpusum_stage_device_mb + (this_device * CPUREDUCE_MB_BLOCKS + sub) * REDUCE_STAGE_STRIDE,
                    next);
            }
            if (*abort_flag) break;
        }
        // Advance the discovery counter for the next reduce on this device (any later kernel is
        // stream-ordered behind this one)
        if (sub == 0 && t == 0)
            stg_release_sys_u32(ctx->cpusum_stage_device + this_device * REDUCE_STAGE_STRIDE,
                                (stage0 + (uint32_t)num_iter) & 0x7fffffffu);
    }
    else
    {
        // Recv blocks: their own discovery counter, advanced by every recv kernel, carries the
        // same global sequence
        __shared__ uint32_t cc;
        if (t == 0)
            cc = (uint32_t)ldg_acquire_sys_u32(ctx->cpusum_stage_recv + this_device * REDUCE_STAGE_STRIDE);
        __syncthreads();
        uint32_t stage0 = cc & 0x7fffffffu;

        for (int i = 0; i < num_iter; ++i)
        {
            uint32_t stage = (stage0 + (uint32_t)i) & 0x7fffffffu;
            if (!wait_cpu(stage + 1u)) break;
            arc_wire_recv<dtype>(host_ptr(MAX_DEVICES, stage), dev_ptr(i), dev_ptr_end(i), lane, stride);
            __syncthreads();
            // Consumption progress lets the CPU reuse accumulator slots; posted every 4th chunk
            // (the ring is deep enough to absorb the conservatism) to cut flag traffic
            if (t == 0 && ((i & 3) == 3 || i == num_iter - 1))
            {
                stg_release_sys_u32(
                    ctx->cpusum_stage_recv_mb + (this_device * CPUREDUCE_MB_BLOCKS + sub) * REDUCE_STAGE_STRIDE,
                    (stage + 1u) & 0x7fffffffu);
            }
            if (*abort_flag) break;
        }
        if (sub == 0 && t == 0)
            stg_release_sys_u32(ctx->cpusum_stage_recv + this_device * REDUCE_STAGE_STRIDE,
                                (stage0 + (uint32_t)num_iter) & 0x7fffffffu);
    }
}

// Single-chunk (decode-size) fast path: one non-cooperative block in stream order does both
// send and recv (saving a kernel launch and a second PCIe read of cpusum_stage_device).
// CUDA-graph-capturable. Multi-chunk payloads take the striped cooperative pipeline above.

template <int dtype>
__global__ __launch_bounds__(NUM_THREADS)
void pg_all_reduce_cpu_single_kernel
(
    PGContext* __restrict__ ctx,
    int this_device,
    uint8_t* __restrict__ data_ptr,
    uint8_t* __restrict__ shbuf_ptr,
    size_t data_size,
    size_t shbuf_size,
    bool contributor,
    uint32_t* abort_flag
)
{
    const uint32_t buf_slot_size = (shbuf_size / (MAX_DEVICES + 1) / 1024) * 1024;
    const uint32_t max_buf_stages = buf_slot_size / CPUREDUCE_CHUNK_SIZE;
    int t = threadIdx.x;

    __shared__ uint32_t s_stage;
    if (t == 0)
        s_stage = (uint32_t)ldg_acquire_sys_u32(ctx->cpusum_stage_device + this_device * REDUCE_STAGE_STRIDE)
                  & 0x7fffffffu;
    __syncthreads();
    uint32_t stage = s_stage;

    if (contributor)
    {
        uint8_t* dst = shbuf_ptr + buf_slot_size * this_device + (stage % max_buf_stages) * CPUREDUCE_CHUNK_SIZE;
        arc_wire_send<dtype>(data_ptr, data_ptr + data_size, dst, t, NUM_THREADS);
    }

    uint32_t target = (stage + 1u) & 0x7fffffffu;
    uint32_t next = contributor ? target : (target | 0x80000000u);
    __syncthreads();
    if (t == 0)
    {
        stg_release_sys_u32(ctx->cpusum_stage_device + this_device * REDUCE_STAGE_STRIDE, next);
        uint32_t spins = 0;
        uint64_t sleep = SYNC_MIN_SLEEP;
        uint64_t deadline = 0;
        while (true)
        {
            uint32_t ep = (uint32_t)ldg_acquire_sys_u32(&ctx->cpusum_stage_cpu);
            if (ep >= target) break;
            if (spins < 256)
            {
                ++spins;
                __nanosleep(32);
            }
            else
            {
                if (!deadline) deadline = sync_deadline();
                __nanosleep(sleep);
                if (sleep < SYNC_MAX_SLEEP) sleep <<= 1;
                else if (check_timeout(ctx, deadline, "pg_all_reduce_cpu_single_kernel"))
                {
                    *abort_flag = 1;
                    break;
                }
            }
        }
    }
    __syncthreads();
    if (*abort_flag) return;

    const uint8_t* src = shbuf_ptr + buf_slot_size * MAX_DEVICES + (stage % max_buf_stages) * CPUREDUCE_CHUNK_SIZE;
    arc_wire_recv<dtype>(src, data_ptr, data_ptr + data_size, t, NUM_THREADS);

    // Keep the recv-side discovery counter (used by the multi-chunk kernel's recv blocks) in
    // step with the global stage sequence
    __syncthreads();
    if (t == 0)
        stg_release_sys_u32(ctx->cpusum_stage_recv + this_device * REDUCE_STAGE_STRIDE, target);
}

void pg_all_reduce_cpu
(
    uintptr_t ctx,
    uintptr_t ctx_dev,
    std::vector<uintptr_t> devices,
    int this_device,
    int master_device,
    at::Tensor& tensor,
    bool contributor,
    uintptr_t shbuf_dev,
    size_t shbuf_size,
    bool is_master,
    at::Tensor& abort_flag
)
{
    const at::cuda::OptionalCUDAGuard device_guard(this_device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    pg_check_timeout(ctx);

    TORCH_CHECK(is_avx_supported(), "AVX is required for tensor-parallel inference using the native backend (use the nccl backend on this CPU)");

    uint32_t device_mask = 0;
    for (int i : devices) device_mask |= (1 << i);

    uint8_t* data_ptr = (uint8_t*) tensor.data_ptr();
    uint8_t* shbuf_ptr = (uint8_t*) shbuf_dev;
    size_t cpu_data_size = tensor.numel() * 2;
    size_t device_data_size = tensor.numel() * tensor.element_size();

    TORCH_CHECK(cpu_data_size % 16 == 0, "data_size must be multiple of 16");
    TORCH_CHECK(tensor.dtype() == at::kFloat || tensor.dtype() == at::kHalf || tensor.dtype() == at::kBFloat16,
                "pg_all_reduce_cpu: Unknown dtype");

    // Every rank reduces a tensor of the same shape, so an empty reduce is a no-op on all of them.
    // It must not reach the job queue either: a zero-size job is the CPU helper's end-of-round marker
    if (!tensor.numel()) return;

    uint32_t* abort_flag_ptr = (uint32_t*) abort_flag.data_ptr();

    // Wire format: fp16 tensors go over an fp16 wire when the CPU can accumulate them (F16C) —
    // exact for two ranks, fp16-rounded beyond, and the GPU-side pack/unpack becomes a plain
    // copy (the PARCK_MODE_BF16 kernels move raw 16-bit words, so they serve both wires).
    // fp32 payloads keep the bf16 wire for range. All ranks and the CPU helper resolve this
    // identically from the tensor dtype + local CPUID
    static const bool no_fp16_wire = [] { const char* e = getenv("EXL3_TP_NO_FP16_WIRE"); return e && strcmp(e, "0") != 0; }();
    bool fp16_wire = tensor.dtype() == at::kHalf && !no_fp16_wire && is_f16c_supported();
    uint32_t wire_dtype = fp16_wire ? REDUCE_WIRE_FP16 : REDUCE_WIRE_BF16;
    if (fp16_wire)
    {
        static const bool trace_wire = [] { const char* e = getenv("EXL3_TP_TRACE_WIRE"); return e && strcmp(e, "0") != 0; }();
        static bool logged = false;
        if (!logged && trace_wire) { logged = true; printf(" -- all_reduce: fp16 wire active\n"); }
    }

    // Single-chunk payloads (all decode-size reduces) take the 1-block fused send+recv path; larger
    // payloads use the cooperative kernel, whose resident blocks pipeline send/recv across chunks
    if (cpu_data_size <= CPUREDUCE_CHUNK_SIZE)
    {
        PGContext* ctx_d = (PGContext*) ctx_dev;
        if (tensor.dtype() == at::kFloat)
        {
            pg_all_reduce_cpu_single_kernel<PARCK_MODE_FLOAT><<<1, NUM_THREADS, 0, stream>>>
                (ctx_d, this_device, data_ptr, shbuf_ptr, device_data_size, shbuf_size, contributor, abort_flag_ptr);
        }
        else if (tensor.dtype() == at::kHalf && !fp16_wire)
        {
            pg_all_reduce_cpu_single_kernel<PARCK_MODE_HALF><<<1, NUM_THREADS, 0, stream>>>
                (ctx_d, this_device, data_ptr, shbuf_ptr, device_data_size, shbuf_size, contributor, abort_flag_ptr);
        }
        else if (tensor.dtype() == at::kBFloat16 || fp16_wire)
        {
            pg_all_reduce_cpu_single_kernel<PARCK_MODE_BF16><<<1, NUM_THREADS, 0, stream>>>
                (ctx_d, this_device, data_ptr, shbuf_ptr, device_data_size, shbuf_size, contributor, abort_flag_ptr);
        }
        else TORCH_CHECK(false, "pg_all_reduce_cpu: Unknown dtype");
    }
    else
    {
        void* kernelArgs[] =
        {
            (void*)& ctx_dev,
            (void*)& device_mask,
            (void*)& this_device,
            (void*)& master_device,
            (void*)& data_ptr,
            (void*)& shbuf_ptr,
            (void*)& device_data_size,
            (void*)& shbuf_size,
            (void*)& contributor,
            (void*)& abort_flag_ptr
        };

        // The three-stage pipeline keeps at most three chunk slots in flight per ring
        {
            const uint32_t buf_slot_size = (shbuf_size / (MAX_DEVICES + 1) / 1024) * 1024;
            TORCH_CHECK(buf_slot_size / CPUREDUCE_CHUNK_SIZE >= 4,
                "R buffer too small for the multi-chunk reduce pipeline (need >= 4 stages per slot)");
        }
        dim3 block_grid(2 * CPUREDUCE_MB_BLOCKS);
        dim3 block_dim(NUM_THREADS);

        if (tensor.dtype() == at::kFloat)
        {
            cudaLaunchCooperativeKernel
            (
                (void*)pg_all_reduce_cpu_kernel<PARCK_MODE_FLOAT>,
                block_grid,
                block_dim,
                kernelArgs,
                0,
                stream
            );
        }
        else if (tensor.dtype() == at::kHalf && !fp16_wire)
        {
            cudaLaunchCooperativeKernel
            (
                (void*)pg_all_reduce_cpu_kernel<PARCK_MODE_HALF>,
                block_grid,
                block_dim,
                kernelArgs,
                0,
                stream
            );
        }
        else if (tensor.dtype() == at::kBFloat16 || fp16_wire)
        {
            cudaLaunchCooperativeKernel
            (
                (void*)pg_all_reduce_cpu_kernel<PARCK_MODE_BF16>,
                block_grid,
                block_dim,
                kernelArgs,
                0,
                stream
            );
        }
        else TORCH_CHECK(false, "pg_all_reduce_cpu: Unknown dtype");
    }

    cuda_check(cudaPeekAtLastError());

    // Master also queues up CPU reduction. Job will be popped in separate CPU reduce process
    if (is_master)
        push_reduce_job((PGContext*) ctx, cpu_data_size, device_mask, wire_dtype);
}

// ---------------------------------------------------------------------------------------------
// Direct GPU-SHM decode all-reduce (no CPU helper process in the critical path)
//
// Each rank writes its 16-byte-vectorized wire payload (8x bf16 or 8x fp16) into its own slot
// in pinned host SHM, publishes its dense-rank stage counter, polls peers directly, and sums
// all contributing ranks in canonical ascending rank order (0..NRANKS-1) in fp32 so every GPU
// produces bit-identical results across architectures.
//
// Ring safety: a rank cannot start stage s+2 without first finishing stage s+1, which required
// every peer to publish stage s+1 (after finishing stage s). With DIRECT_REDUCE_SLOTS = 8 (>=3),
// no rank can ever overwrite a slot still being read by a peer, with zero recv-ack flags.

template <int dtype>
__device__ __forceinline__ uint4 direct_pack_u4(const uint8_t* data, int i)
{
    if constexpr (dtype == PARCK_MODE_FLOAT)
    {
        const uint4* d4 = (const uint4*) data;
        uint4 v0 = d4[2 * i];
        uint4 v1 = d4[2 * i + 1];
        return uint4 {
            ((v0.y + 0x8000u) & 0xffff0000u) | ((v0.x + 0x8000u) >> 16),
            ((v0.w + 0x8000u) & 0xffff0000u) | ((v0.z + 0x8000u) >> 16),
            ((v1.y + 0x8000u) & 0xffff0000u) | ((v1.x + 0x8000u) >> 16),
            ((v1.w + 0x8000u) & 0xffff0000u) | ((v1.z + 0x8000u) >> 16)
        };
    }
    else
    {
        // PARCK_MODE_HALF (fp16 wire) and PARCK_MODE_BF16 (bf16 wire): raw 16B copy
        return ((const uint4*) data)[i];
    }
}

template <int dtype>
__device__ __forceinline__ void direct_unpack_8f(uint4 p, float out[8])
{
    if constexpr (dtype == PARCK_MODE_HALF)
    {
        half2 h0 = *reinterpret_cast<const half2*>(&p.x);
        half2 h1 = *reinterpret_cast<const half2*>(&p.y);
        half2 h2 = *reinterpret_cast<const half2*>(&p.z);
        half2 h3 = *reinterpret_cast<const half2*>(&p.w);
        out[0] = __half2float(h0.x); out[1] = __half2float(h0.y);
        out[2] = __half2float(h1.x); out[3] = __half2float(h1.y);
        out[4] = __half2float(h2.x); out[5] = __half2float(h2.y);
        out[6] = __half2float(h3.x); out[7] = __half2float(h3.y);
    }
    else
    {
        out[0] = __uint_as_float(p.x << 16);
        out[1] = __uint_as_float(p.x & 0xffff0000u);
        out[2] = __uint_as_float(p.y << 16);
        out[3] = __uint_as_float(p.y & 0xffff0000u);
        out[4] = __uint_as_float(p.z << 16);
        out[5] = __uint_as_float(p.z & 0xffff0000u);
        out[6] = __uint_as_float(p.w << 16);
        out[7] = __uint_as_float(p.w & 0xffff0000u);
    }
}

template <int dtype>
__device__ __forceinline__ void direct_round_wire_8f(float acc[8])
{
    if constexpr (dtype == PARCK_MODE_HALF)
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            acc[k] = __half2float(__float2half_rn(acc[k]));
    }
    else
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            acc[k] = __uint_as_float((__float_as_uint(acc[k]) + 0x8000u) & 0xffff0000u);
    }
}

template <int dtype>
__device__ __forceinline__ void direct_store_8f(uint8_t* data, int i, const float acc[8])
{
    if constexpr (dtype == PARCK_MODE_FLOAT)
    {
        uint4* d4 = (uint4*) data;
        d4[2 * i] = uint4 {
            (__float_as_uint(acc[0]) + 0x8000u) & 0xffff0000u,
            (__float_as_uint(acc[1]) + 0x8000u) & 0xffff0000u,
            (__float_as_uint(acc[2]) + 0x8000u) & 0xffff0000u,
            (__float_as_uint(acc[3]) + 0x8000u) & 0xffff0000u
        };
        d4[2 * i + 1] = uint4 {
            (__float_as_uint(acc[4]) + 0x8000u) & 0xffff0000u,
            (__float_as_uint(acc[5]) + 0x8000u) & 0xffff0000u,
            (__float_as_uint(acc[6]) + 0x8000u) & 0xffff0000u,
            (__float_as_uint(acc[7]) + 0x8000u) & 0xffff0000u
        };
    }
    else if constexpr (dtype == PARCK_MODE_HALF)
    {
        half2 h0 = __floats2half2_rn(acc[0], acc[1]);
        half2 h1 = __floats2half2_rn(acc[2], acc[3]);
        half2 h2 = __floats2half2_rn(acc[4], acc[5]);
        half2 h3 = __floats2half2_rn(acc[6], acc[7]);
        uint4 packed;
        packed.x = *reinterpret_cast<uint32_t*>(&h0);
        packed.y = *reinterpret_cast<uint32_t*>(&h1);
        packed.z = *reinterpret_cast<uint32_t*>(&h2);
        packed.w = *reinterpret_cast<uint32_t*>(&h3);
        ((uint4*) data)[i] = packed;
    }
    else
    {
        uint4 packed {
            (((__float_as_uint(acc[1]) + 0x8000u) & 0xffff0000u) | ((__float_as_uint(acc[0]) + 0x8000u) >> 16)),
            (((__float_as_uint(acc[3]) + 0x8000u) & 0xffff0000u) | ((__float_as_uint(acc[2]) + 0x8000u) >> 16)),
            (((__float_as_uint(acc[5]) + 0x8000u) & 0xffff0000u) | ((__float_as_uint(acc[4]) + 0x8000u) >> 16)),
            (((__float_as_uint(acc[7]) + 0x8000u) & 0xffff0000u) | ((__float_as_uint(acc[6]) + 0x8000u) >> 16))
        };
        ((uint4*) data)[i] = packed;
    }
}

template <int NRANKS>
__device__ __forceinline__ uint32_t direct_sync_peers
(
    PGContext* __restrict__ ctx,
    int rank,
    uint32_t stage,
    bool contributor,
    uint32_t* abort_flag
)
{
    uint32_t target = (stage + 1u) & 0x7fffffffu;
    uint32_t pub = contributor ? target : (target | 0x80000000u);
    stg_release_sys_u32(ctx->direct_stage_rank + rank * REDUCE_STAGE_STRIDE, pub);

    uint32_t cmask = contributor ? (1u << rank) : 0u;
    #pragma unroll
    for (int r = 0; r < NRANKS; ++r)
    {
        if (r == rank) continue;
        uint32_t spins = 0;
        uint64_t sleep = SYNC_MIN_SLEEP;
        uint64_t deadline = 0;
        uint32_t fv = 0;
        while (true)
        {
            fv = (uint32_t)ldg_acquire_sys_u32(ctx->direct_stage_rank + r * REDUCE_STAGE_STRIDE);
            if ((fv & 0x7fffffffu) >= target) break;
            if (spins < 256)
            {
                ++spins;
                __nanosleep(32);
            }
            else
            {
                if (!deadline) deadline = sync_deadline();
                __nanosleep(sleep);
                if (sleep < SYNC_MAX_SLEEP) sleep <<= 1;
                else if (check_timeout(ctx, deadline, "pg_all_reduce_direct"))
                {
                    *abort_flag = 1;
                    return 0u;
                }
            }
        }
        if ((fv & 0x80000000u) == 0u) cmask |= (1u << r);
    }
    return cmask;
}

template <int dtype, int NRANKS>
__global__ __launch_bounds__(NUM_THREADS)
void pg_all_reduce_direct_kernel
(
    PGContext* __restrict__ ctx,
    uint8_t* __restrict__ shbuf_ptr,
    uint8_t* __restrict__ data_ptr,
    int n8,
    int rank,
    uint32_t stage,
    bool contributor,
    uint32_t* abort_flag
)
{
    int t = threadIdx.x;
    uint32_t slot = stage & (DIRECT_REDUCE_SLOTS - 1u);
    uint4* my_dst = (uint4*)(shbuf_ptr + (size_t)(rank * DIRECT_REDUCE_SLOTS + slot) * DIRECT_REDUCE_SLOT_BYTES);

    // Keep first 16B pack in register when the whole payload fits in one pass (common q_len=1 case)
    uint4 cached_pack = {0, 0, 0, 0};
    if (contributor)
    {
        if (n8 <= NUM_THREADS)
        {
            if (t < n8)
            {
                cached_pack = direct_pack_u4<dtype>(data_ptr, t);
                my_dst[t] = cached_pack;
            }
        }
        else
        {
            for (int i = t; i < n8; i += NUM_THREADS)
                my_dst[i] = direct_pack_u4<dtype>(data_ptr, i);
        }
    }
    __syncthreads();

    __shared__ uint32_t s_cmask;
    if (t == 0)
        s_cmask = direct_sync_peers<NRANKS>(ctx, rank, stage, contributor, abort_flag);
    __syncthreads();
    if (*abort_flag) return;
    uint32_t cmask = s_cmask;

    for (int i = t; i < n8; i += NUM_THREADS)
    {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        bool first = true;
        #pragma unroll
        for (int r = 0; r < NRANKS; ++r)
        {
            if (!(cmask & (1u << r))) continue;
            uint4 p;
            if (r == rank)
                p = (n8 <= NUM_THREADS) ? cached_pack : direct_pack_u4<dtype>(data_ptr, i);
            else
            {
                const uint4* peer_src = (const uint4*)(shbuf_ptr + (size_t)(r * DIRECT_REDUCE_SLOTS + slot) * DIRECT_REDUCE_SLOT_BYTES);
                p = peer_src[i];
            }
            float vals[8];
            direct_unpack_8f<dtype>(p, vals);
            if (first)
            {
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] = vals[k];
                first = false;
            }
            else
            {
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] += vals[k];
            }
        }
        direct_store_8f<dtype>(data_ptr, i, acc);
    }
}

void pg_all_reduce_direct
(
    uintptr_t ctx,
    uintptr_t ctx_dev,
    int world_size,
    int rank,
    int this_device,
    at::Tensor& tensor,
    bool contributor,
    uintptr_t shbuf_dev,
    uint32_t stage,
    at::Tensor& abort_flag
)
{
    const at::cuda::OptionalCUDAGuard device_guard(this_device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    pg_check_timeout(ctx);

    const size_t numel = tensor.numel();
    if (!numel) return;
    TORCH_CHECK(numel % 8 == 0, "pg_all_reduce_direct: numel must be multiple of 8");
    TORCH_CHECK(numel * 2 <= DIRECT_REDUCE_SLOT_BYTES, "pg_all_reduce_direct: payload exceeds slot size");
    TORCH_CHECK(world_size >= 2 && world_size <= 4, "pg_all_reduce_direct: unsupported world_size");

    PGContext* ctx_d = (PGContext*) ctx_dev;
    uint8_t* shbuf_ptr = (uint8_t*) shbuf_dev;
    uint8_t* data_ptr = (uint8_t*) tensor.data_ptr();
    uint32_t* abort_flag_ptr = (uint32_t*) abort_flag.data_ptr();
    int n8 = (int)(numel >> 3);

    #define LAUNCH_DIRECT(DTYPE) \
        do { \
            if (world_size == 2) \
                pg_all_reduce_direct_kernel<DTYPE, 2><<<1, NUM_THREADS, 0, stream>>>(ctx_d, shbuf_ptr, data_ptr, n8, rank, stage, contributor, abort_flag_ptr); \
            else if (world_size == 3) \
                pg_all_reduce_direct_kernel<DTYPE, 3><<<1, NUM_THREADS, 0, stream>>>(ctx_d, shbuf_ptr, data_ptr, n8, rank, stage, contributor, abort_flag_ptr); \
            else \
                pg_all_reduce_direct_kernel<DTYPE, 4><<<1, NUM_THREADS, 0, stream>>>(ctx_d, shbuf_ptr, data_ptr, n8, rank, stage, contributor, abort_flag_ptr); \
        } while (0)

    if (tensor.dtype() == at::kFloat) LAUNCH_DIRECT(PARCK_MODE_FLOAT);
    else if (tensor.dtype() == at::kHalf) LAUNCH_DIRECT(PARCK_MODE_HALF);
    else if (tensor.dtype() == at::kBFloat16) LAUNCH_DIRECT(PARCK_MODE_BF16);
    else TORCH_CHECK(false, "pg_all_reduce_direct: Unknown dtype");
    #undef LAUNCH_DIRECT

    cuda_check(cudaPeekAtLastError());
}

// ---------------------------------------------------------------------------------------------
// Fused Direct GPU-SHM All-Reduce + Residual Add (residual_x += reduced) + RMSNorm -> y_norm
//
// Parallelizes multiple rows across warps of the 1024-thread block (rows=1 -> 32 warps/row,
// rows=2 -> 16 warps/row, rows=4 -> 8 warps/row, rows=5..8 -> 4 warps/row, etc.) so MTP verify
// batches reduce and normalize all rows concurrently in one pass.

template <int py_dtype, int NRANKS>
__global__ __launch_bounds__(NUM_THREADS)
void pg_all_reduce_direct_resid_rmsnorm_kernel
(
    PGContext* __restrict__ ctx,
    uint8_t* __restrict__ shbuf_ptr,
    const uint8_t* __restrict__ partial_y,
    uint8_t* __restrict__ residual_x,
    const uint8_t* __restrict__ norm_w,
    uint8_t* __restrict__ y_norm,
    int rows,
    int dim,
    float eps,
    float constant_bias,
    float constant_scale,
    int res_fp16,
    int w_mode,       // 0 = unweighted, 1 = fp16 weight, 2 = bf16 weight
    int out_fp32,
    int rank,
    uint32_t stage,
    bool contributor,
    uint32_t* abort_flag
)
{
    int t = threadIdx.x;
    int d8 = dim >> 3;
    int n8 = rows * d8;
    uint32_t slot = stage & (DIRECT_REDUCE_SLOTS - 1u);
    uint4* my_dst = (uint4*)(shbuf_ptr + (size_t)(rank * DIRECT_REDUCE_SLOTS + slot) * DIRECT_REDUCE_SLOT_BYTES);

    // Phase 1: send partial_y (16B vectorized wire format)
    uint4 cached_pack = {0, 0, 0, 0};
    if (contributor)
    {
        if (n8 <= NUM_THREADS)
        {
            if (t < n8)
            {
                cached_pack = direct_pack_u4<py_dtype>(partial_y, t);
                my_dst[t] = cached_pack;
            }
        }
        else
        {
            for (int i = t; i < n8; i += NUM_THREADS)
                my_dst[i] = direct_pack_u4<py_dtype>(partial_y, i);
        }
    }
    __syncthreads();

    __shared__ uint32_t s_cmask;
    if (t == 0)
        s_cmask = direct_sync_peers<NRANKS>(ctx, rank, stage, contributor, abort_flag);
    __syncthreads();
    if (*abort_flag) return;
    uint32_t cmask = s_cmask;

    // Phase 2: partition 32 warps evenly across rows (exact floor division, so rows=3 gets 10 warps/row
    // and rows=5 gets 6 warps/row -> 960/1024 active threads instead of wasting 37.5% on next-pow2)
    int warp_id = t >> 5;
    int lane_id = t & 31;
    int row_groups = (rows < 32) ? rows : 32;
    int warps_per_row = 32 / row_groups;
    int row_slot = warp_id / warps_per_row;
    int local_warp = warp_id - row_slot * warps_per_row;
    int local_t = local_warp * 32 + lane_id;
    int row_threads = warps_per_row * 32;

    __shared__ float s_warp_sum[32];

    for (int row_base = 0; row_base < rows; row_base += row_groups)
    {
        int row = (row_slot < row_groups) ? (row_base + row_slot) : rows;
        float sq = 0.0f;
        float cached_x[4][8];
        bool keep_reg = (d8 <= 4 * row_threads);

        if (row < rows)
        {
            size_t row_off = (size_t)row * dim;
            int iter = 0;
            for (int j = local_t; j < d8; j += row_threads, ++iter)
            {
                int i = row * d8 + j;
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                bool first = true;
                #pragma unroll
                for (int r = 0; r < NRANKS; ++r)
                {
                    if (!(cmask & (1u << r))) continue;
                    uint4 p;
                    if (r == rank)
                        p = (n8 <= NUM_THREADS && i == t) ? cached_pack : direct_pack_u4<py_dtype>(partial_y, i);
                    else
                    {
                        const uint4* peer_src = (const uint4*)(shbuf_ptr + (size_t)(r * DIRECT_REDUCE_SLOTS + slot) * DIRECT_REDUCE_SLOT_BYTES);
                        p = peer_src[i];
                    }
                    float vals[8];
                    direct_unpack_8f<py_dtype>(p, vals);
                    if (first)
                    {
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) acc[k] = vals[k];
                        first = false;
                    }
                    else
                    {
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) acc[k] += vals[k];
                    }
                }
                direct_round_wire_8f<py_dtype>(acc);

                // residual_x += acc (matching norm.cu's add_resid_in rounding)
                float xv[8];
                if (res_fp16)
                {
                    uint4 rv = ((const uint4*)((const half*)residual_x + row_off))[j];
                    half2 h0 = *reinterpret_cast<const half2*>(&rv.x);
                    half2 h1 = *reinterpret_cast<const half2*>(&rv.y);
                    half2 h2 = *reinterpret_cast<const half2*>(&rv.z);
                    half2 h3 = *reinterpret_cast<const half2*>(&rv.w);
                    h0 = __floats2half2_rn(__half2float(h0.x) + acc[0], __half2float(h0.y) + acc[1]);
                    h1 = __floats2half2_rn(__half2float(h1.x) + acc[2], __half2float(h1.y) + acc[3]);
                    h2 = __floats2half2_rn(__half2float(h2.x) + acc[4], __half2float(h2.y) + acc[5]);
                    h3 = __floats2half2_rn(__half2float(h3.x) + acc[6], __half2float(h3.y) + acc[7]);
                    uint4 out_r;
                    out_r.x = *reinterpret_cast<uint32_t*>(&h0);
                    out_r.y = *reinterpret_cast<uint32_t*>(&h1);
                    out_r.z = *reinterpret_cast<uint32_t*>(&h2);
                    out_r.w = *reinterpret_cast<uint32_t*>(&h3);
                    ((uint4*)((half*)residual_x + row_off))[j] = out_r;
                    xv[0] = __half2float(h0.x); xv[1] = __half2float(h0.y);
                    xv[2] = __half2float(h1.x); xv[3] = __half2float(h1.y);
                    xv[4] = __half2float(h2.x); xv[5] = __half2float(h2.y);
                    xv[6] = __half2float(h3.x); xv[7] = __half2float(h3.y);
                }
                else
                {
                    float4* rx4 = (float4*)((float*)residual_x + row_off);
                    float4 r0 = rx4[2 * j];
                    float4 r1 = rx4[2 * j + 1];
                    xv[0] = r0.x + acc[0]; xv[1] = r0.y + acc[1];
                    xv[2] = r0.z + acc[2]; xv[3] = r0.w + acc[3];
                    xv[4] = r1.x + acc[4]; xv[5] = r1.y + acc[5];
                    xv[6] = r1.z + acc[6]; xv[7] = r1.w + acc[7];
                    rx4[2 * j]     = float4{xv[0], xv[1], xv[2], xv[3]};
                    rx4[2 * j + 1] = float4{xv[4], xv[5], xv[6], xv[7]};
                }

                #pragma unroll
                for (int k = 0; k < 8; ++k)
                {
                    sq = fmaf(xv[k], xv[k], sq);
                    if (keep_reg) cached_x[iter][k] = xv[k];
                }
            }
        }

        // Warp + deterministic cross-warp reduction for this row
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sq += __shfl_xor_sync(0xffffffffu, sq, off);

        float rsum = 0.0f;
        if (warps_per_row > 1)
        {
            if (lane_id == 0) s_warp_sum[warp_id] = sq;
            __syncthreads();
            if (row < rows)
            {
                int wbase = row_slot * warps_per_row;
                for (int w = 0; w < warps_per_row; ++w)
                    rsum += s_warp_sum[wbase + w];
            }
        }
        else
        {
            rsum = sq;
        }

        if (row < rows)
        {
            float rmf = rsqrtf(rsum / (float)dim + eps) * constant_scale;
            size_t row_off = (size_t)row * dim;
            int iter = 0;
            for (int j = local_t; j < d8; j += row_threads, ++iter)
            {
                float xv[8];
                if (keep_reg)
                {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) xv[k] = cached_x[iter][k];
                }
                else if (res_fp16)
                {
                    uint4 rv = ((const uint4*)((const half*)residual_x + row_off))[j];
                    half2 h0 = *reinterpret_cast<const half2*>(&rv.x);
                    half2 h1 = *reinterpret_cast<const half2*>(&rv.y);
                    half2 h2 = *reinterpret_cast<const half2*>(&rv.z);
                    half2 h3 = *reinterpret_cast<const half2*>(&rv.w);
                    xv[0] = __half2float(h0.x); xv[1] = __half2float(h0.y);
                    xv[2] = __half2float(h1.x); xv[3] = __half2float(h1.y);
                    xv[4] = __half2float(h2.x); xv[5] = __half2float(h2.y);
                    xv[6] = __half2float(h3.x); xv[7] = __half2float(h3.y);
                }
                else
                {
                    const float4* rx4 = (const float4*)((const float*)residual_x + row_off);
                    float4 r0 = rx4[2 * j];
                    float4 r1 = rx4[2 * j + 1];
                    xv[0] = r0.x; xv[1] = r0.y; xv[2] = r0.z; xv[3] = r0.w;
                    xv[4] = r1.x; xv[5] = r1.y; xv[6] = r1.z; xv[7] = r1.w;
                }

                if (w_mode == 1)
                {
                    uint4 wv = ((const uint4*)norm_w)[j];
                    half2 h0 = *reinterpret_cast<const half2*>(&wv.x);
                    half2 h1 = *reinterpret_cast<const half2*>(&wv.y);
                    half2 h2 = *reinterpret_cast<const half2*>(&wv.z);
                    half2 h3 = *reinterpret_cast<const half2*>(&wv.w);
                    float w[8] = {
                        __half2float(h0.x) + constant_bias, __half2float(h0.y) + constant_bias,
                        __half2float(h1.x) + constant_bias, __half2float(h1.y) + constant_bias,
                        __half2float(h2.x) + constant_bias, __half2float(h2.y) + constant_bias,
                        __half2float(h3.x) + constant_bias, __half2float(h3.y) + constant_bias
                    };
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) xv[k] = xv[k] * w[k] * rmf;
                }
                else if (w_mode == 2)
                {
                    uint4 wv = ((const uint4*)norm_w)[j];
                    float w[8] = {
                        __uint_as_float(wv.x << 16) + constant_bias,
                        __uint_as_float(wv.x & 0xffff0000u) + constant_bias,
                        __uint_as_float(wv.y << 16) + constant_bias,
                        __uint_as_float(wv.y & 0xffff0000u) + constant_bias,
                        __uint_as_float(wv.z << 16) + constant_bias,
                        __uint_as_float(wv.z & 0xffff0000u) + constant_bias,
                        __uint_as_float(wv.w << 16) + constant_bias,
                        __uint_as_float(wv.w & 0xffff0000u) + constant_bias
                    };
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) xv[k] = xv[k] * w[k] * rmf;
                }
                else
                {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) xv[k] = xv[k] * rmf;
                }

                if (out_fp32)
                {
                    float4* yo4 = (float4*)((float*)y_norm + row_off);
                    yo4[2 * j]     = float4{xv[0], xv[1], xv[2], xv[3]};
                    yo4[2 * j + 1] = float4{xv[4], xv[5], xv[6], xv[7]};
                }
                else
                {
                    half2 o0 = __floats2half2_rn(xv[0], xv[1]);
                    half2 o1 = __floats2half2_rn(xv[2], xv[3]);
                    half2 o2 = __floats2half2_rn(xv[4], xv[5]);
                    half2 o3 = __floats2half2_rn(xv[6], xv[7]);
                    uint4 packed;
                    packed.x = *reinterpret_cast<uint32_t*>(&o0);
                    packed.y = *reinterpret_cast<uint32_t*>(&o1);
                    packed.z = *reinterpret_cast<uint32_t*>(&o2);
                    packed.w = *reinterpret_cast<uint32_t*>(&o3);
                    ((uint4*)((half*)y_norm + row_off))[j] = packed;
                }
            }
        }

        if (warps_per_row > 1 && row_base + row_groups < rows)
            __syncthreads();
    }
}

void pg_all_reduce_direct_resid_rmsnorm
(
    uintptr_t ctx,
    uintptr_t ctx_dev,
    int world_size,
    int rank,
    int this_device,
    const at::Tensor& partial_y,
    at::Tensor& residual_x,
    const c10::optional<at::Tensor>& norm_w,
    at::Tensor& y_norm,
    float eps,
    float constant_bias,
    float constant_scale,
    bool contributor,
    uintptr_t shbuf_dev,
    uint32_t stage,
    at::Tensor& abort_flag
)
{
    const at::cuda::OptionalCUDAGuard device_guard(this_device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    pg_check_timeout(ctx);

    const size_t numel = partial_y.numel();
    if (!numel) return;
    int dim = (int) partial_y.size(-1);
    int rows = (int) (numel / dim);
    TORCH_CHECK(dim % 8 == 0, "pg_all_reduce_direct_resid_rmsnorm: dim must be multiple of 8");
    TORCH_CHECK(numel * 2 <= DIRECT_REDUCE_SLOT_BYTES, "pg_all_reduce_direct_resid_rmsnorm: payload exceeds slot size");
    TORCH_CHECK(world_size >= 2 && world_size <= 4, "pg_all_reduce_direct_resid_rmsnorm: unsupported world_size");
    TORCH_CHECK(residual_x.dtype() == at::kFloat || residual_x.dtype() == at::kHalf, "bad residual_x dtype");
    TORCH_CHECK(y_norm.dtype() == at::kFloat || y_norm.dtype() == at::kHalf, "bad y_norm dtype");

    int res_fp16 = (residual_x.dtype() == at::kHalf) ? 1 : 0;
    int out_fp32 = (y_norm.dtype() == at::kFloat) ? 1 : 0;
    int w_mode = 0;
    const uint8_t* w_ptr = nullptr;
    if (norm_w.has_value())
    {
        const at::Tensor& wt = norm_w.value();
        w_ptr = (const uint8_t*) wt.data_ptr();
        if (wt.dtype() == at::kHalf) w_mode = 1;
        else if (wt.dtype() == at::kBFloat16) w_mode = 2;
        else TORCH_CHECK(false, "pg_all_reduce_direct_resid_rmsnorm: unsupported norm_w dtype");
    }

    PGContext* ctx_d = (PGContext*) ctx_dev;
    uint8_t* shbuf_ptr = (uint8_t*) shbuf_dev;
    const uint8_t* py_ptr = (const uint8_t*) partial_y.data_ptr();
    uint8_t* rx_ptr = (uint8_t*) residual_x.data_ptr();
    uint8_t* yn_ptr = (uint8_t*) y_norm.data_ptr();
    uint32_t* abort_flag_ptr = (uint32_t*) abort_flag.data_ptr();

    #define LAUNCH_FUSED(DTYPE) \
        do { \
            if (world_size == 2) \
                pg_all_reduce_direct_resid_rmsnorm_kernel<DTYPE, 2><<<1, NUM_THREADS, 0, stream>>> \
                    (ctx_d, shbuf_ptr, py_ptr, rx_ptr, w_ptr, yn_ptr, rows, dim, eps, constant_bias, constant_scale, res_fp16, w_mode, out_fp32, rank, stage, contributor, abort_flag_ptr); \
            else if (world_size == 3) \
                pg_all_reduce_direct_resid_rmsnorm_kernel<DTYPE, 3><<<1, NUM_THREADS, 0, stream>>> \
                    (ctx_d, shbuf_ptr, py_ptr, rx_ptr, w_ptr, yn_ptr, rows, dim, eps, constant_bias, constant_scale, res_fp16, w_mode, out_fp32, rank, stage, contributor, abort_flag_ptr); \
            else \
                pg_all_reduce_direct_resid_rmsnorm_kernel<DTYPE, 4><<<1, NUM_THREADS, 0, stream>>> \
                    (ctx_d, shbuf_ptr, py_ptr, rx_ptr, w_ptr, yn_ptr, rows, dim, eps, constant_bias, constant_scale, res_fp16, w_mode, out_fp32, rank, stage, contributor, abort_flag_ptr); \
        } while (0)

    if (partial_y.dtype() == at::kFloat) LAUNCH_FUSED(PARCK_MODE_FLOAT);
    else if (partial_y.dtype() == at::kHalf) LAUNCH_FUSED(PARCK_MODE_HALF);
    else if (partial_y.dtype() == at::kBFloat16) LAUNCH_FUSED(PARCK_MODE_BF16);
    else TORCH_CHECK(false, "pg_all_reduce_direct_resid_rmsnorm: Unknown partial_y dtype");
    #undef LAUNCH_FUSED

    cuda_check(cudaPeekAtLastError());
}