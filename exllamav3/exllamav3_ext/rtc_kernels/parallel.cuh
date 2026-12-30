// Runtime-compiled (NVRTC / hipRTC) native TP collective and MoE CPU-handoff flag kernels.
// Replaces parallel/{barrier,all_reduce,broadcast,gather,all_reduce_cpu}.cu and cpu/moe_handoff.cu.
//
// Selected via -DKERNEL_KIND=<0..11>:
//   0:  pg_barrier_rtc
//   1:  pg_all_reduce_rtc                    (cooperative, gridDim.x=2, self-resetting grid_barrier)
//   2:  pg_broadcast_rtc                     (K_PRODUCER in {0,1}, K_WIDE in {0,1})
//   3:  pg_broadcast_ll_rtc                  (K_PRODUCER in {0,1}, K_WIDE in {0,1})
//   4:  pg_gather_rtc                        (cooperative, self-resetting grid_barrier)
//   5:  pg_gather_small_rtc                  (cooperative, gridDim.x=1)
//   6:  pg_all_reduce_cpu_rtc                (K_DTYPE in {0,1,2}; cooperative, no grid sync)
//   7:  pg_all_reduce_cpu_single_rtc         (K_DTYPE in {0,1,2})
//   8:  pg_all_reduce_direct_rtc             (K_DTYPE in {0,1,2}, K_NRANKS in {2,3,4})
//   9:  pg_all_reduce_direct_resid_rmsnorm_rtc (K_DTYPE in {0,1,2}, K_NRANKS in {2,3,4})
//   10: moe_flag_write_rtc                   (K_BITS in {32,64})
//   11: moe_flag_wait_rtc                    (K_BITS in {32,64})

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
    #error "KERNEL_KIND must be defined"
#endif

// ============================================================================================
// Shared PGContext layout & helpers (must match parallel/context.cuh bit-for-bit)
// ============================================================================================

#if KERNEL_KIND <= 9

static constexpr int PG_MAX_DEVICES           = 16;
static constexpr u64 PG_BROADCAST_STAGE_SIZE  = 16384u;
static constexpr int PG_MAX_REDUCE_JOBS       = 2048;
static constexpr int PG_REDUCE_STAGE_STRIDE   = 64 / sizeof(u32);
static constexpr int PG_CPUREDUCE_MB_BLOCKS   = 4;
static constexpr int PG_NUM_THREADS           = 1024;
static constexpr u64 PG_CPUREDUCE_CHUNK_SIZE  = (u64) PG_NUM_THREADS * 128u;
static constexpr u32 PG_DIRECT_REDUCE_SLOTS   = 8u;
static constexpr u64 PG_DIRECT_REDUCE_SLOT_B  = 128u * 1024u;
static constexpr u32 PG_SYNC_MIN_SLEEP        = 64u;
static constexpr u32 PG_SYNC_MAX_SLEEP        = 1024u;
static constexpr u64 PG_SYNC_TIMEOUT_SEC      = 2ull;

struct RtcReduceJob
{
    u64 data_size;
    u32 device_mask;
    u32 wire_dtype;
};

struct alignas(64) RtcPGContext
{
    u32 sync_timeout;
    char sync_timeout_name[64];
    alignas(16) u32 barrier_arrive[PG_MAX_DEVICES];
    alignas(16) u32 barrier_release[PG_MAX_DEVICES];
    alignas(16) u32 broadcast_stage_device[PG_MAX_DEVICES];
    alignas(16) u32 reduce_stage_produced[PG_MAX_DEVICES];
    alignas(16) u32 reduce_stage_consumed[PG_MAX_DEVICES];
    alignas(16) u32 gather_stage_produced[PG_MAX_DEVICES];
    alignas(16) u32 gather_stage_consumed[PG_MAX_DEVICES];

    alignas(64) u32 broadcast_ll_epoch; char _pad0[64 - sizeof(u32)];
    alignas(64) u32 broadcast_ll_sequence_device[PG_MAX_DEVICES];
    alignas(64) u32 reduce_jobs_head; char _pad1[64 - sizeof(u32)];
    alignas(64) u32 reduce_jobs_tail; char _pad2[64 - sizeof(u32)];
    alignas(64) u32 cpusum_stage_device[PG_MAX_DEVICES * PG_REDUCE_STAGE_STRIDE];
    alignas(64) u32 cpusum_stage_device_mb[PG_MAX_DEVICES * PG_CPUREDUCE_MB_BLOCKS * PG_REDUCE_STAGE_STRIDE];
    alignas(64) u32 cpusum_stage_recv[PG_MAX_DEVICES * PG_REDUCE_STAGE_STRIDE];
    alignas(64) u32 cpusum_stage_recv_mb[PG_MAX_DEVICES * PG_CPUREDUCE_MB_BLOCKS * PG_REDUCE_STAGE_STRIDE];
    alignas(64) u32 cpusum_stage_cpu; char _pad4[64 - sizeof(u32)];
    alignas(64) u32 direct_stage_rank[PG_MAX_DEVICES * PG_REDUCE_STAGE_STRIDE];
    RtcReduceJob reduce_jobs[PG_MAX_REDUCE_JOBS];
};

static_assert(sizeof(RtcPGContext) == 12160 + 16 * PG_MAX_REDUCE_JOBS, "PGContext size mismatch");

RTC_INLINE u64 pg_sync_deadline()
{
    return rtc_globaltimer_ns() + PG_SYNC_TIMEOUT_SEC * 45000000000ull;
}

RTC_INLINE u32 pg_check_timeout_dev(RtcPGContext* ctx, u64 deadline, const char* name)
{
    if (rtc_ldg_acquire_sys_u32(&ctx->sync_timeout)) return 1u;
    u32 timeout = rtc_globaltimer_ns() >= deadline ? 1u : 0u;
    if (timeout && threadIdx.x == 0)
    {
        char* dst = ctx->sync_timeout_name;
        int i = 0;
        #pragma unroll 8
        for (; i < 63 && name[i]; ++i) dst[i] = name[i];
        dst[i] = 0;
        rtc_stg_release_sys_u32(&ctx->sync_timeout, 1u);
    }
    return timeout;
}

RTC_INLINE void pg_barrier_inner
(
    RtcPGContext* __restrict__ ctx,
    u32 device_mask,
    int this_device,
    int coordinator_device,
    u32* abort_flag
)
{
    if (!blockIdx.x && !blockIdx.y && !blockIdx.z && !threadIdx.x && !threadIdx.y && !threadIdx.z)
    {
        u32* arrive  = ctx->barrier_arrive;
        u32* release = ctx->barrier_release;

        if (this_device == coordinator_device)
        {
            u64 deadline = pg_sync_deadline();
            u32 pending = device_mask & ~(1u << this_device);
            u32 seq[PG_MAX_DEVICES];

            u32 sleep = PG_SYNC_MIN_SLEEP;
            while (pending)
            {
                u32 pending_t = pending;
                RTC_UNROLL
                for (int i = 0; i < PG_MAX_DEVICES; i += 4)
                {
                    u32 pmask = (pending >> i) & 0x0fu;
                    if (!pmask) continue;

                    uint4 a = rtc_ldg_cv_u128((const uint4*) (arrive + i));
                    uint4 r = rtc_ldg_cv_u128((const uint4*) (release + i));
                    if ((pmask & 1u) && a.x != r.x) { pending &= ~(1u << (i + 0)); seq[i + 0] = a.x; }
                    if ((pmask & 2u) && a.y != r.y) { pending &= ~(1u << (i + 1)); seq[i + 1] = a.y; }
                    if ((pmask & 4u) && a.z != r.z) { pending &= ~(1u << (i + 2)); seq[i + 2] = a.z; }
                    if ((pmask & 8u) && a.w != r.w) { pending &= ~(1u << (i + 3)); seq[i + 3] = a.w; }
                }

                if (pending == pending_t)
                {
                    rtc_nanosleep(sleep);
                    if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
                    else *abort_flag = pg_check_timeout_dev(ctx, deadline, "barrier");
                    if (*abort_flag) break;
                }
                else sleep = PG_SYNC_MIN_SLEEP;
            }

            u32 arrived = device_mask & ~(1u << this_device) & ~pending;
            if (arrived)
            {
                rtc_threadfence_system();
                RTC_UNROLL
                for (int i = 0; i < PG_MAX_DEVICES; ++i)
                    if (arrived & (1u << i)) rtc_stg_wt_u32(release + i, seq[i]);
            }
        }
        else
        {
            u64 deadline = pg_sync_deadline();
            const u32 s = rtc_ldg_cv_u32(release + this_device) + 1u;
            rtc_stg_release_sys_u32(arrive + this_device, s);

            u32 sleep = PG_SYNC_MIN_SLEEP;
            while (rtc_ldg_acquire_sys_u32(release + this_device) != s)
            {
                rtc_nanosleep(sleep);
                if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
                else *abort_flag = pg_check_timeout_dev(ctx, deadline, "barrier");
                if (*abort_flag) break;
            }
        }
    }
    __syncthreads();
}

RTC_INLINE u32 pg_synced_read_u32
(
    RtcPGContext* ctx,
    u64* p,
    u32 cookie,
    u64 deadline,
    u32* timeout,
    const char* timeout_name
)
{
    u32 sleep = PG_SYNC_MIN_SLEEP;
    u64 packed;
    while (true)
    {
        packed = rtc_ldg_acquire_sys_u64(p);
        u32 got_cookie = (u32) (packed >> 32);
        if (cookie == got_cookie) break;
        rtc_nanosleep(sleep);
        if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
        else
        {
            *timeout = pg_check_timeout_dev(ctx, deadline, timeout_name);
            if (*timeout) break;
        }
    }
    return (u32) (packed & 0xffffffffu);
}

RTC_INLINE void pg_synced_write_u32(u64* p, u32 v, u32 cookie)
{
    u64 packed = ((u64) cookie << 32) | (u64) v;
    rtc_stg_release_sys_u64(p, packed);
}

#endif

// ============================================================================================
// KERNEL_KIND 0: pg_barrier_rtc
// ============================================================================================

#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(1)
void pg_barrier_rtc
(
    RtcPGContext* __restrict__ ctx,
    const u32 device_mask,
    const int this_device,
    const int coordinator_device,
    u32* abort_flag
)
{
    pg_barrier_inner(ctx, device_mask, this_device, coordinator_device, abort_flag);
}

// ============================================================================================
// KERNEL_KIND 1: pg_all_reduce_rtc (ring all-reduce, cooperative 2 blocks)
// ============================================================================================

#elif KERNEL_KIND == 1

static constexpr int AR_BATCH_STAGE = 2;

extern "C" __global__ __launch_bounds__(1024)
void pg_all_reduce_rtc
(
    RtcPGContext* __restrict__ ctx,
    const u32 device_mask,
    int this_device,
    int master_device,
    u8* __restrict__ data_ptr,
    u8* __restrict__ shbuf_ptr,
    const u64 data_size,
    const u64 shbuf_size,
    u32* abort_flag,
    u32* grid_barrier
)
{
    int t = threadIdx.x;
    __shared__ int r;
    int dir = blockIdx.x;

    int num_ranks = rtc_popc(device_mask);
    if (num_ranks <= 1) return;
    u8* data_end = data_ptr + data_size;
    const u64 reduce_stage_size = (u64) blockDim.x * sizeof(uint4);

    u64 rank_shbuf_size = (shbuf_size / (u64) num_ranks / reduce_stage_size) * reduce_stage_size;
    u64 segment_size = RTC_CEIL_DIV(data_size, (u64) num_ranks);
    segment_size = RTC_CEIL_DIV(segment_size, reduce_stage_size) * reduce_stage_size;

    int num_stages = (int) (segment_size / reduce_stage_size);
    int num_buf_stages = (int) (rank_shbuf_size / reduce_stage_size);
    bool no_overflow = num_stages * 2 * (num_ranks - 1) < num_buf_stages - 2;

    auto shbuf_stage_ptr = [&](int rank, int stage_idx)
    {
        return shbuf_ptr + (u64) rank * rank_shbuf_size + (u64) (stage_idx % num_buf_stages) * reduce_stage_size;
    };
    auto data_stage_ptr = [&](int segment_idx, int stage_idx)
    {
        return data_ptr + (u64) segment_idx * segment_size + (u64) (stage_idx % num_stages) * reduce_stage_size;
    };
    auto wait_min_stage = [&](u32* stage_ptr, int min_stage, u64 deadline)
    {
        if (t == 0)
        {
            u32 sleep = PG_SYNC_MIN_SLEEP;
            while ((int) rtc_ldg_acquire_sys_u32(stage_ptr) < min_stage)
            {
                rtc_nanosleep(sleep);
                if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
                else *abort_flag = pg_check_timeout_dev(ctx, deadline, "all_reduce");
                if (*abort_flag) break;
            }
        }
        __syncthreads();
    };
    auto stage_ready = [&](u32* stage_ptr, int min_stage) -> bool
    {
        if (t == 0)
            r = ((int) rtc_ldg_acquire_sys_u32(stage_ptr) >= min_stage) ? 1 : 0;
        __syncthreads();
        return r != 0;
    };

    int this_rank = rtc_popc(device_mask & ((1u << this_device) - 1u));
    int dst_rank = (this_rank + 1) % num_ranks;
    int src_rank = (this_rank + num_ranks - 1) % num_ranks;

    for (int iter = 0; iter < (num_ranks - 1) * 2; ++iter)
    {
        u64 deadline = pg_sync_deadline();
        int send_seg = (this_rank + num_ranks * 2 - iter) % num_ranks;
        int recv_seg = (this_rank + num_ranks * 2 - iter - 1) % num_ranks;

        int stage_beg = iter * num_stages;
        int stage_end = stage_beg + num_stages;
        int stage_send = stage_beg;
        int stage_recv = stage_beg;
        u32 sleep = PG_SYNC_MIN_SLEEP;

        if (dir == 0)
        {
            while (stage_recv < stage_end)
            {
                __shared__ u32 sr;
                if (t == 0)
                    sr = rtc_ldg_acquire_sys_u32(ctx->reduce_stage_produced + src_rank);
                __syncthreads();
                u32 ready_s = sr;

                if ((u32) stage_recv < ready_s)
                {
                    while ((u32) stage_recv < ready_s)
                    {
                        sleep = PG_SYNC_MIN_SLEEP;
                        if (iter < num_ranks - 1)
                        {
                            float4* src = (float4*) shbuf_stage_ptr(this_rank, stage_recv);
                            float4* dst = (float4*) data_stage_ptr(recv_seg, stage_recv);
                            if (dst + t < (float4*) data_end)
                            {
                                float4 a = dst[t];
                                float4 b = src[t];
                                a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
                                dst[t] = a;
                            }
                        }
                        else
                        {
                            uint4* src = (uint4*) shbuf_stage_ptr(this_rank, stage_recv);
                            uint4* dst = (uint4*) data_stage_ptr(recv_seg, stage_recv);
                            if (dst + t < (uint4*) data_end) dst[t] = src[t];
                        }
                        stage_recv++;
                    }
                    __syncthreads();
                    if (t == 0)
                        rtc_stg_release_sys_u32(ctx->reduce_stage_consumed + this_rank, (u32) stage_recv);
                }
                else
                {
                    rtc_nanosleep(sleep);
                    if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
                    else *abort_flag = pg_check_timeout_dev(ctx, deadline, "all_reduce (1)");
                    if (*abort_flag) break;
                }
            }
        }

        if (dir == 1)
        {
            while (stage_send < stage_end)
            {
                bool ready_send = stage_send < stage_end &&
                                  (no_overflow || stage_ready(ctx->reduce_stage_consumed + dst_rank,
                                                              stage_send - num_buf_stages + 1 + AR_BATCH_STAGE));
                if (ready_send)
                {
                    for (int i = 0; i < AR_BATCH_STAGE && stage_send < stage_end; ++i)
                    {
                        sleep = PG_SYNC_MIN_SLEEP;
                        uint4* src = (uint4*) data_stage_ptr(send_seg, stage_send);
                        uint4* dst = (uint4*) shbuf_stage_ptr(dst_rank, stage_send);
                        if (src + t < (uint4*) data_end) dst[t] = src[t];
                        stage_send++;
                    }
                    __syncthreads();
                    if (t == 0)
                        rtc_stg_release_sys_u32(ctx->reduce_stage_produced + this_rank, (u32) stage_send);
                }
                else
                {
                    rtc_nanosleep(sleep);
                    if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
                    else *abort_flag = pg_check_timeout_dev(ctx, deadline, "all_reduce (2)");
                    if (*abort_flag) break;
                }
            }
            wait_min_stage(ctx->reduce_stage_consumed + dst_rank, stage_end, deadline);
        }

        rtc_grid_sync(grid_barrier);
        if (*((volatile u32*) abort_flag)) break;
    }

    pg_barrier_inner(ctx, device_mask, this_device, master_device, abort_flag);

    if (t == 0)
    {
        ctx->reduce_stage_consumed[dst_rank] = 0u;
        ctx->reduce_stage_produced[this_rank] = 0u;
        rtc_threadfence_system();
    }
}

// ============================================================================================
// KERNEL_KIND 2 & 3: pg_broadcast_rtc / pg_broadcast_ll_rtc
// ============================================================================================

#elif KERNEL_KIND == 2

template <bool IS_PRODUCER, typename copy_t>
RTC_INLINE void pg_broadcast_body
(
    RtcPGContext* __restrict__ ctx,
    const u32 device_mask,
    const int this_device,
    const int src_device,
    u8* __restrict__ data_ptr,
    u8* __restrict__ shbuf_ptr,
    const u64 data_size,
    const u64 shbuf_size,
    u32* abort_flag
)
{
    int t = threadIdx.x;
    const u64 stage_size = PG_BROADCAST_STAGE_SIZE;
    int num_buffered_stages = (int) (shbuf_size / stage_size);
    int num_stages = (int) RTC_CEIL_DIV(data_size, stage_size);
    int local_stage = 0;

    u8* data_end = data_ptr + data_size;
    u32* broadcast_stages_ptr = &ctx->broadcast_stage_device[0];

    if constexpr (IS_PRODUCER)
    {
        auto produce_next_stage = [&]()
        {
            u8* src_ptr = data_ptr + (u64) local_stage * stage_size;
            u8* dst_ptr = shbuf_ptr + (u64) (local_stage % num_buffered_stages) * stage_size;
            u64 s_chunk_size = RTC_MIN(stage_size, (u64) (data_end - src_ptr));

            u64 bulk_size = (s_chunk_size / sizeof(copy_t)) * sizeof(copy_t);
            u8* src_end = src_ptr + bulk_size;
            src_ptr += sizeof(copy_t) * (u64) t;
            dst_ptr += sizeof(copy_t) * (u64) t;
            while (src_ptr < src_end)
            {
                *((copy_t*) dst_ptr) = *((const copy_t*) src_ptr);
                src_ptr += sizeof(copy_t) * PG_NUM_THREADS;
                dst_ptr += sizeof(copy_t) * PG_NUM_THREADS;
            }
            if constexpr (sizeof(copy_t) > sizeof(u16))
            {
                src_ptr = src_end + sizeof(u16) * (u64) t;
                dst_ptr = shbuf_ptr + (u64) (local_stage % num_buffered_stages) * stage_size + bulk_size + sizeof(u16) * (u64) t;
                while (src_ptr < src_end + s_chunk_size - bulk_size)
                {
                    *((u16*) dst_ptr) = *((const u16*) src_ptr);
                    src_ptr += sizeof(u16) * PG_NUM_THREADS;
                    dst_ptr += sizeof(u16) * PG_NUM_THREADS;
                }
            }
        };

        auto wait_consumers_stage = [&](u32 stage)
        {
            if (threadIdx.x == 0)
            {
                u64 deadline = pg_sync_deadline();
                u32 pending = device_mask & ~(1u << this_device);
                u32 sleep = PG_SYNC_MIN_SLEEP;
                while (pending)
                {
                    const int r = rtc_ffs(pending) - 1;
                    if (rtc_ldg_acquire_sys_u32(broadcast_stages_ptr + r) >= stage)
                    {
                        pending &= (pending - 1u);
                        sleep = PG_SYNC_MIN_SLEEP;
                    }
                    else rtc_nanosleep(sleep);
                    if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
                    else *abort_flag = pg_check_timeout_dev(ctx, deadline, "broadcast");
                    if (*abort_flag) break;
                }
            }
            __syncthreads();
        };

        while (local_stage < num_stages && !(*abort_flag))
        {
            produce_next_stage();
            local_stage++;
            __syncthreads();
            if (t == 0)
                rtc_stg_release_sys_u32(broadcast_stages_ptr + this_device, (u32) local_stage);
            int target = local_stage < num_stages ? RTC_MAX(0, local_stage - num_buffered_stages + 2) : local_stage;
            wait_consumers_stage((u32) target);
        }
    }
    else
    {
        auto wait_producer_stage = [&](u32 stage)
        {
            if (threadIdx.x == 0)
            {
                u64 deadline = pg_sync_deadline();
                u32 sleep = PG_SYNC_MIN_SLEEP;
                while (rtc_ldg_acquire_sys_u32(broadcast_stages_ptr + src_device) <= stage)
                {
                    rtc_nanosleep(sleep);
                    if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
                    else *abort_flag = pg_check_timeout_dev(ctx, deadline, "broadcast");
                    if (*abort_flag) break;
                }
            }
            __syncthreads();
        };

        auto consume_next_stage = [&]()
        {
            u8* src_ptr = shbuf_ptr + (u64) (local_stage % num_buffered_stages) * stage_size;
            u8* dst_ptr = data_ptr + (u64) local_stage * stage_size;
            u64 r_chunk_size = RTC_MIN(stage_size, (u64) (data_end - dst_ptr));

            u64 bulk_size = (r_chunk_size / sizeof(copy_t)) * sizeof(copy_t);
            u8* src_end = src_ptr + bulk_size;
            src_ptr += sizeof(copy_t) * (u64) t;
            dst_ptr += sizeof(copy_t) * (u64) t;
            while (src_ptr < src_end)
            {
                *((copy_t*) dst_ptr) = *((const copy_t*) src_ptr);
                src_ptr += sizeof(copy_t) * PG_NUM_THREADS;
                dst_ptr += sizeof(copy_t) * PG_NUM_THREADS;
            }
            if constexpr (sizeof(copy_t) > sizeof(u16))
            {
                src_ptr = src_end + sizeof(u16) * (u64) t;
                dst_ptr = data_ptr + (u64) local_stage * stage_size + bulk_size + sizeof(u16) * (u64) t;
                while (src_ptr < src_end + r_chunk_size - bulk_size)
                {
                    *((u16*) dst_ptr) = *((const u16*) src_ptr);
                    src_ptr += sizeof(u16) * PG_NUM_THREADS;
                    dst_ptr += sizeof(u16) * PG_NUM_THREADS;
                }
            }
        };

        while (local_stage < num_stages && !(*abort_flag))
        {
            wait_producer_stage((u32) local_stage);
            consume_next_stage();
            local_stage++;
            __syncthreads();
            if (t == 0)
                rtc_stg_release_sys_u32(&broadcast_stages_ptr[this_device], (u32) local_stage);
        }
    }

    if constexpr (IS_PRODUCER)
    {
        if (threadIdx.x == 0)
        {
            for (u32 pending = device_mask; pending; pending &= (pending - 1u))
                rtc_stg_release_sys_u32(broadcast_stages_ptr + (rtc_ffs(pending) - 1), 0u);
            rtc_threadfence_system();
        }
    }

    pg_barrier_inner(ctx, device_mask, this_device, src_device, abort_flag);
}

extern "C" __global__ __launch_bounds__(1024)
void pg_broadcast_rtc
(
    RtcPGContext* __restrict__ ctx,
    const u32 device_mask,
    const int this_device,
    const int src_device,
    u8* __restrict__ data_ptr,
    u8* __restrict__ shbuf_ptr,
    const u64 data_size,
    const u64 shbuf_size,
    u32* abort_flag
)
{
#if K_WIDE
    pg_broadcast_body<(K_PRODUCER != 0), uint4>(ctx, device_mask, this_device, src_device, data_ptr, shbuf_ptr, data_size, shbuf_size, abort_flag);
#else
    pg_broadcast_body<(K_PRODUCER != 0), u16>(ctx, device_mask, this_device, src_device, data_ptr, shbuf_ptr, data_size, shbuf_size, abort_flag);
#endif
}

#elif KERNEL_KIND == 3

static constexpr int BC_LL_THREADS = 256;

template <bool IS_PRODUCER, typename copy_t>
RTC_INLINE void pg_broadcast_ll_body
(
    RtcPGContext* __restrict__ ctx,
    u32 device_mask,
    int this_device,
    int src_device,
    u8* __restrict__ data_ptr,
    u8* __restrict__ shbuf_ptr,
    u64 data_size,
    u64 shbuf_size,
    u32* abort_flag
)
{
    (void) src_device;
    int t = threadIdx.x;

    __shared__ u32 cookie_s;
    if (threadIdx.x == 0)
    {
        u32 sequence = rtc_ldg_acquire_sys_u32(ctx->broadcast_ll_sequence_device + this_device);
        u64 deadline = pg_sync_deadline();
        u32 sleep = PG_SYNC_MIN_SLEEP;
        while ((cookie_s = rtc_ldg_acquire_sys_u32(&ctx->broadcast_ll_epoch)) == sequence)
        {
            rtc_nanosleep(sleep);
            if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
            else *abort_flag = pg_check_timeout_dev(ctx, deadline, "pg_broadcast_ll_kernel sequence");
            if (*abort_flag) break;
        }
    }
    __syncthreads();
    u32 cookie = cookie_s;

    u64 iter_size = shbuf_size / sizeof(u64);
    u64 num_items = RTC_CEIL_DIV(data_size, (u64) sizeof(copy_t));
    int num_iters = (int) RTC_CEIL_DIV(num_items, iter_size);
    for (int iter = 0; iter < num_iters; ++iter)
    {
        copy_t* chunk = ((copy_t*) data_ptr) + (u64) iter * iter_size;
        int chunk_items = (int) RTC_MIN(iter_size, num_items - (u64) iter * iter_size);
        u64* shbuf_pack = (u64*) shbuf_ptr;

        if constexpr (IS_PRODUCER)
        {
            for (int i = t; i < chunk_items; i += BC_LL_THREADS)
            {
                u64 item_end = ((u64) iter * iter_size + (u64) i + 1u) * sizeof(copy_t);
                u32 item = item_end <= data_size
                    ? (u32) chunk[i]
                    : (u32) *((const u16*) (data_ptr + data_size - sizeof(u16)));
                pg_synced_write_u32(shbuf_pack + i, item, cookie);
            }
        }
        else
        {
            u64 deadline = pg_sync_deadline();
            for (int i = t; i < chunk_items && !(*abort_flag); i += BC_LL_THREADS)
            {
                u64 item_end = ((u64) iter * iter_size + (u64) i + 1u) * sizeof(copy_t);
                u32 item = pg_synced_read_u32(ctx, shbuf_pack + i, cookie, deadline, abort_flag, "pg_broadcast_ll_kernel");
                if (item_end <= data_size)
                    chunk[i] = (copy_t) item;
                else
                    *((u16*) (data_ptr + data_size - sizeof(u16))) = (u16) item;
            }
        }

        __syncthreads();
        if (t == 0)
        {
            u32* sequence_ptr = ctx->broadcast_ll_sequence_device;
            rtc_stg_release_sys_u32(sequence_ptr + this_device, cookie);

            if constexpr (IS_PRODUCER)
            {
                u64 deadline = pg_sync_deadline();
                u32 pending = device_mask & ~(1u << this_device);
                u32 sleep = PG_SYNC_MIN_SLEEP;
                while (pending)
                {
                    int device = rtc_ffs(pending) - 1;
                    if (rtc_ldg_acquire_sys_u32(sequence_ptr + device) == cookie)
                    {
                        pending &= (pending - 1u);
                        sleep = PG_SYNC_MIN_SLEEP;
                    }
                    else rtc_nanosleep(sleep);
                    if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
                    else *abort_flag = pg_check_timeout_dev(ctx, deadline, "pg_broadcast_ll_kernel acknowledgement");
                    if (*abort_flag) break;
                }
                rtc_stg_release_sys_u32(&ctx->broadcast_ll_epoch, cookie + 1u);
            }
        }
        __syncthreads();
        cookie++;
    }
}

extern "C" __global__ __launch_bounds__(256)
void pg_broadcast_ll_rtc
(
    RtcPGContext* __restrict__ ctx,
    u32 device_mask,
    int this_device,
    int src_device,
    u8* __restrict__ data_ptr,
    u8* __restrict__ shbuf_ptr,
    u64 data_size,
    u64 shbuf_size,
    u32* abort_flag
)
{
#if K_WIDE
    pg_broadcast_ll_body<(K_PRODUCER != 0), u32>(ctx, device_mask, this_device, src_device, data_ptr, shbuf_ptr, data_size, shbuf_size, abort_flag);
#else
    pg_broadcast_ll_body<(K_PRODUCER != 0), u16>(ctx, device_mask, this_device, src_device, data_ptr, shbuf_ptr, data_size, shbuf_size, abort_flag);
#endif
}

// ============================================================================================
// KERNEL_KIND 4 & 5: pg_gather_rtc / pg_gather_small_rtc
// ============================================================================================

#elif KERNEL_KIND == 4 || KERNEL_KIND == 5

struct RtcOffsets
{
    int v[PG_MAX_DEVICES + 1];
};

#if KERNEL_KIND == 4

static constexpr int GATHER_BATCH_STAGE = 2;

extern "C" __global__ __launch_bounds__(1024)
void pg_gather_rtc
(
    RtcPGContext* __restrict__ ctx,
    const u32 device_mask,
    const int this_device,
    const int out_device,
    u8* __restrict__ data_ptr,
    u8* __restrict__ out_data_ptr,
    const RtcOffsets all_offsets,
    const int batch,
    u8* __restrict__ shbuf_ptr,
    const u64 data_size,
    const u64 shbuf_size,
    u32* abort_flag,
    u32* grid_barrier
)
{
    int t = threadIdx.x;
    __shared__ u32 r;
    u8* data_end = data_ptr + data_size;

    int num_ranks = rtc_popc(device_mask);
    if (num_ranks <= 1) return;
    int this_rank = rtc_popc(device_mask & ((1u << this_device) - 1u));

    const u64 stage_size = (u64) blockDim.x * sizeof(uint4);
    u64 rank_shbuf_size = (shbuf_size / (u64) num_ranks / stage_size) * stage_size;
    int num_buf_stages = (int) (rank_shbuf_size / stage_size);
    int ldim = all_offsets.v[this_device + 1] - all_offsets.v[this_device];

    auto shbuf_stage_ptr = [&](int rank, int stage_idx)
    {
        return shbuf_ptr + (u64) rank * rank_shbuf_size + (u64) (stage_idx % num_buf_stages) * stage_size;
    };
    auto data_stage_ptr = [&](int stage_idx)
    {
        return data_ptr + (u64) stage_idx * stage_size;
    };
    auto wait_min_stage = [&](u32* stage_ptr, int min_stage, u64 deadline)
    {
        if (t == 0)
        {
            u32 sleep = PG_SYNC_MIN_SLEEP;
            while ((int) rtc_ldg_acquire_sys_u32(stage_ptr) < min_stage)
            {
                rtc_nanosleep(sleep);
                if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
                else *abort_flag = pg_check_timeout_dev(ctx, deadline, "gather (0)");
                if (*abort_flag) break;
            }
        }
        __syncthreads();
    };
    auto stage_ready = [&](u32* stage_ptr, int min_stage) -> bool
    {
        if (t == 0)
            r = ((int) rtc_ldg_acquire_sys_u32(stage_ptr) >= min_stage) ? 1u : 0u;
        __syncthreads();
        return r != 0u;
    };

    bool is_consumer = (this_device == out_device);
    if (is_consumer)
    {
        int src_rank = blockIdx.x;
        int src_device = rtc_nth_set_bit(device_mask, src_rank + 1);
        u64 stride = (u64) all_offsets.v[PG_MAX_DEVICES];

        if (src_rank == this_rank)
        {
            u64 bytes_to_copy = data_size;
            u64 dst_offset = (u64) all_offsets.v[this_device];
            int num_stages = (int) RTC_CEIL_DIV(bytes_to_copy, stage_size);
            for (int stage = 0; stage < num_stages; ++stage)
            {
                uint4* src = (uint4*) data_stage_ptr(stage);
                u64 copy_t = (u64) stage * stage_size + (u64) t * 16u;
                if (copy_t < bytes_to_copy)
                {
                    u64 row = copy_t / (u64) ldim;
                    u64 col = copy_t % (u64) ldim;
                    u64 out_t = row * stride + col + dst_offset;
                    *((uint4*) (out_data_ptr + out_t)) = src[t];
                }
            }
        }
        else
        {
            u64 src_ldim = (u64) (all_offsets.v[src_device + 1] - all_offsets.v[src_device]);
            u64 bytes_to_recv = src_ldim * (u64) batch;
            u64 dst_offset = (u64) all_offsets.v[src_device];
            int num_stages = (int) RTC_CEIL_DIV(bytes_to_recv, stage_size);
            u32 sleep = PG_SYNC_MIN_SLEEP;
            u64 deadline = pg_sync_deadline();

            int stage_recv = 0;
            while (stage_recv < num_stages)
            {
                if (t == 0)
                    r = rtc_ldg_acquire_sys_u32(ctx->gather_stage_produced + src_rank);
                __syncthreads();
                u32 ready_s = r;

                if ((u32) stage_recv < ready_s)
                {
                    while ((u32) stage_recv < ready_s)
                    {
                        sleep = PG_SYNC_MIN_SLEEP;
                        uint4* src = (uint4*) shbuf_stage_ptr(src_rank, stage_recv);
                        u64 recv_t = (u64) stage_recv * stage_size + (u64) t * 16u;
                        if (recv_t < bytes_to_recv)
                        {
                            u64 row = recv_t / src_ldim;
                            u64 col = recv_t % src_ldim;
                            u64 out_t = row * stride + col + dst_offset;
                            *((uint4*) (out_data_ptr + out_t)) = src[t];
                        }
                        stage_recv++;
                    }
                    __syncthreads();
                    if (t == 0)
                        rtc_stg_release_sys_u32(ctx->gather_stage_consumed + src_rank, (u32) stage_recv);
                }
                else
                {
                    rtc_nanosleep(sleep);
                    if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
                    else *abort_flag = pg_check_timeout_dev(ctx, deadline, "gather (1)");
                    if (*abort_flag) break;
                }
            }
        }
    }
    else
    {
        u64 bytes_to_send = data_size;
        int num_stages = (int) RTC_CEIL_DIV(bytes_to_send, stage_size);
        bool no_overflow = num_stages < num_buf_stages - 2;
        u32 sleep = PG_SYNC_MIN_SLEEP;
        u64 deadline = pg_sync_deadline();

        int stage_send = 0;
        while (stage_send < num_stages)
        {
            bool ready_send = stage_send < num_stages;
            if (ready_send && !no_overflow)
                if (!stage_ready(ctx->gather_stage_consumed + this_rank, stage_send - num_buf_stages + 1 + GATHER_BATCH_STAGE))
                    ready_send = false;

            if (ready_send)
            {
                for (int i = 0; i < GATHER_BATCH_STAGE && stage_send < num_stages; ++i)
                {
                    sleep = PG_SYNC_MIN_SLEEP;
                    uint4* src = (uint4*) data_stage_ptr(stage_send);
                    uint4* dst = (uint4*) shbuf_stage_ptr(this_rank, stage_send);
                    if (src + t < (uint4*) data_end) dst[t] = src[t];
                    stage_send++;
                }
                __syncthreads();
                if (t == 0)
                    rtc_stg_release_sys_u32(ctx->gather_stage_produced + this_rank, (u32) stage_send);
            }
            else
            {
                rtc_nanosleep(sleep);
                if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
                else *abort_flag = pg_check_timeout_dev(ctx, deadline, "gather (2)");
                if (*abort_flag) break;
            }
        }

        wait_min_stage(ctx->gather_stage_consumed + this_rank, num_stages, deadline);
        if (t == 0)
        {
            ctx->gather_stage_consumed[this_rank] = 0u;
            ctx->gather_stage_produced[this_rank] = 0u;
            rtc_threadfence_system();
        }
    }

    rtc_grid_sync(grid_barrier);
    pg_barrier_inner(ctx, device_mask, this_device, out_device, abort_flag);
}

#else // KERNEL_KIND == 5

static constexpr int GATHER_SMALL_THREADS = 256;

extern "C" __global__ __launch_bounds__(256)
void pg_gather_small_rtc
(
    RtcPGContext* __restrict__ ctx,
    const u32 device_mask,
    const int this_device,
    const int out_device,
    u8* __restrict__ data_ptr,
    u8* __restrict__ out_data_ptr,
    const RtcOffsets all_offsets,
    const int batch,
    u8* __restrict__ shbuf_ptr,
    const u64 data_size,
    u32* abort_flag
)
{
    int t = threadIdx.x;
    int this_rank = rtc_popc(device_mask & ((1u << this_device) - 1u));
    u64 this_shbuf_offset = (u64) all_offsets.v[this_device] * (u64) batch;

    for (u64 i = (u64) t; i < data_size; i += GATHER_SMALL_THREADS)
        shbuf_ptr[this_shbuf_offset + i] = data_ptr[i];

    __syncthreads();
    if (t == 0)
        rtc_stg_release_sys_u32(ctx->gather_stage_produced + this_rank, 1u);

    if (this_device == out_device)
    {
        u64 stride = (u64) all_offsets.v[PG_MAX_DEVICES];
        for (u32 pending = device_mask; pending; pending &= (pending - 1u))
        {
            int src_device = rtc_ffs(pending) - 1;
            int src_rank = rtc_popc(device_mask & ((1u << src_device) - 1u));
            int src_ldim = all_offsets.v[src_device + 1] - all_offsets.v[src_device];

            if (t == 0)
            {
                u32 sleep = PG_SYNC_MIN_SLEEP;
                u64 deadline = pg_sync_deadline();
                while (!(*abort_flag) && rtc_ldg_acquire_sys_u32(ctx->gather_stage_produced + src_rank) < 1u)
                {
                    rtc_nanosleep(sleep);
                    if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
                    else *abort_flag = pg_check_timeout_dev(ctx, deadline, "gather_small");
                }
                rtc_stg_release_sys_u32(ctx->gather_stage_produced + src_rank, 0u);
            }
            if (src_ldim == 0) continue;
            __syncthreads();
            if (*abort_flag) break;

            u64 src_shbuf_offset = (u64) all_offsets.v[src_device] * (u64) batch;
            u64 bytes_to_copy = (u64) src_ldim * (u64) batch;
            for (u64 i = (u64) t; i < bytes_to_copy; i += GATHER_SMALL_THREADS)
            {
                u64 row = i / (u64) src_ldim;
                u64 col = i % (u64) src_ldim;
                u64 out_i = row * stride + (u64) all_offsets.v[src_device] + col;
                out_data_ptr[out_i] = shbuf_ptr[src_shbuf_offset + i];
            }
            __syncthreads();
        }
    }

    pg_barrier_inner(ctx, device_mask, this_device, out_device, abort_flag);
}

#endif

// ============================================================================================
// KERNEL_KIND 6..9: CPU-assisted & Direct GPU-SHM all-reduce kernels
// ============================================================================================

#elif KERNEL_KIND >= 6 && KERNEL_KIND <= 9

static constexpr int PARCK_MODE_FLOAT = 0;
static constexpr int PARCK_MODE_HALF  = 1;
static constexpr int PARCK_MODE_BF16  = 2;

#if KERNEL_KIND == 6 || KERNEL_KIND == 7

template <int DTYPE>
RTC_INLINE void arc_wire_send(const u8* src8, const u8* src_end8, u8* dst8, int lane, int stride)
{
    if constexpr (DTYPE == PARCK_MODE_FLOAT)
    {
        const uint4* src = (const uint4*) src8;
        const uint4* src_end = (const uint4*) src_end8;
        uint2* dst = (uint2*) dst8;
        while (src + lane < src_end)
        {
            uint4 v = src[lane];
            uint2 pack{
                ((v.y + 0x8000u) & 0xffff0000u) | ((v.x + 0x8000u) >> 16),
                ((v.w + 0x8000u) & 0xffff0000u) | ((v.z + 0x8000u) >> 16)
            };
            dst[lane] = pack;
            src += stride;
            dst += stride;
        }
    }
    else if constexpr (DTYPE == PARCK_MODE_BF16)
    {
        const uint2* src = (const uint2*) src8;
        const uint2* src_end = (const uint2*) src_end8;
        uint2* dst = (uint2*) dst8;
        while (src + lane < src_end)
        {
            dst[lane] = src[lane];
            src += stride;
            dst += stride;
        }
    }
    else
    {
        const uint2* src = (const uint2*) src8;
        const uint2* src_end = (const uint2*) src_end8;
        uint2* dst = (uint2*) dst8;
        while (src + lane < src_end)
        {
            uint2 hs = src[lane];
            float2 f0 = rtc_h2_to_f2(rtc_h2_from_u32(hs.x));
            float2 f1 = rtc_h2_to_f2(rtc_h2_from_u32(hs.y));
            u32 vx = (u32) rtc_float_as_int(f0.x);
            u32 vy = (u32) rtc_float_as_int(f0.y);
            u32 vz = (u32) rtc_float_as_int(f1.x);
            u32 vw = (u32) rtc_float_as_int(f1.y);
            uint2 pack{
                ((vy + 0x8000u) & 0xffff0000u) | ((vx + 0x8000u) >> 16),
                ((vw + 0x8000u) & 0xffff0000u) | ((vz + 0x8000u) >> 16)
            };
            dst[lane] = pack;
            src += stride;
            dst += stride;
        }
    }
}

template <int DTYPE>
RTC_INLINE void arc_wire_recv(const u8* src8, u8* dst8, const u8* dst_end8, int lane, int stride)
{
    if constexpr (DTYPE == PARCK_MODE_FLOAT)
    {
        const uint2* src = (const uint2*) src8;
        uint4* dst = (uint4*) dst8;
        const uint4* dst_end = (const uint4*) dst_end8;
        while (dst + lane < dst_end)
        {
            uint2 pack = src[lane];
            dst[lane] = uint4{ pack.x << 16, pack.x & 0xffff0000u, pack.y << 16, pack.y & 0xffff0000u };
            src += stride;
            dst += stride;
        }
    }
    else if constexpr (DTYPE == PARCK_MODE_BF16)
    {
        const uint2* src = (const uint2*) src8;
        uint2* dst = (uint2*) dst8;
        const uint2* dst_end = (const uint2*) dst_end8;
        while (dst + lane < dst_end)
        {
            dst[lane] = src[lane];
            src += stride;
            dst += stride;
        }
    }
    else
    {
        const uint2* src = (const uint2*) src8;
        uint2* dst = (uint2*) dst8;
        const uint2* dst_end = (const uint2*) dst_end8;
        while (dst + lane < dst_end)
        {
            uint2 pack = src[lane];
            float fx = rtc_int_as_float((i32) (pack.x << 16));
            float fy = rtc_int_as_float((i32) (pack.x & 0xffff0000u));
            float fz = rtc_int_as_float((i32) (pack.y << 16));
            float fw = rtc_int_as_float((i32) (pack.y & 0xffff0000u));
            dst[lane] = uint2{
                rtc_u32_from_h2(rtc_f2_to_h2(fx, fy)),
                rtc_u32_from_h2(rtc_f2_to_h2(fz, fw))
            };
            src += stride;
            dst += stride;
        }
    }
}

#if KERNEL_KIND == 6

extern "C" __global__ __launch_bounds__(1024)
void pg_all_reduce_cpu_rtc
(
    RtcPGContext* __restrict__ ctx,
    u32 device_mask,
    int this_device,
    int master_device,
    u8* __restrict__ data_ptr,
    u8* __restrict__ shbuf_ptr,
    u64 data_size,
    u64 shbuf_size,
    int contributor,
    u32* abort_flag
)
{
    (void) device_mask;
    (void) master_device;
    constexpr int DTYPE = K_DTYPE;

    const u32 buf_slot_size = (u32) ((shbuf_size / (PG_MAX_DEVICES + 1) / 1024u) * 1024u);
    const u32 max_buf_stages = (u32) (buf_slot_size / PG_CPUREDUCE_CHUNK_SIZE);

    auto host_ptr = [&](int device, u32 stage_idx)
    {
        return shbuf_ptr + (u64) buf_slot_size * (u64) device + (u64) (stage_idx % max_buf_stages) * PG_CPUREDUCE_CHUNK_SIZE;
    };
    auto dev_ptr = [&](u32 chunk_idx)
    {
        if constexpr (DTYPE == PARCK_MODE_FLOAT)
            return data_ptr + (u64) chunk_idx * PG_CPUREDUCE_CHUNK_SIZE * 2u;
        else
            return data_ptr + (u64) chunk_idx * PG_CPUREDUCE_CHUNK_SIZE;
    };
    u8* data_end = data_ptr + data_size;
    auto dev_ptr_end = [&](u32 chunk_idx)
    {
        u8* p = (DTYPE == PARCK_MODE_FLOAT)
            ? (data_ptr + (u64) (chunk_idx + 1u) * PG_CPUREDUCE_CHUNK_SIZE * 2u)
            : (data_ptr + (u64) (chunk_idx + 1u) * PG_CPUREDUCE_CHUNK_SIZE);
        return p < data_end ? p : data_end;
    };

    int t = threadIdx.x;
    bool send_dir = (int) blockIdx.x < PG_CPUREDUCE_MB_BLOCKS;
    int sub = (int) blockIdx.x % PG_CPUREDUCE_MB_BLOCKS;
    int lane = sub * PG_NUM_THREADS + t;
    const int stride = PG_CPUREDUCE_MB_BLOCKS * PG_NUM_THREADS;

    int num_iter = (DTYPE == PARCK_MODE_FLOAT)
        ? (int) RTC_CEIL_DIV(data_size, PG_CPUREDUCE_CHUNK_SIZE * 2u)
        : (int) RTC_CEIL_DIV(data_size, PG_CPUREDUCE_CHUNK_SIZE);

    __shared__ int s_wait_ok;
    __shared__ u32 s_cpu_seen;
    u32 cpu_seen = 0u;
    auto wait_cpu = [&](u32 target) -> bool
    {
        if (cpu_seen >= target) return true;
        if (t == 0)
        {
            s_wait_ok = 1;
            u64 deadline = pg_sync_deadline();
            u32 sleep = PG_SYNC_MIN_SLEEP;
            while (true)
            {
                u32 ep = rtc_ldg_acquire_sys_u32(&ctx->cpusum_stage_cpu);
                s_cpu_seen = ep;
                if (ep >= target) break;
                rtc_nanosleep(sleep);
                if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
                else if (pg_check_timeout_dev(ctx, deadline, "pg_all_reduce_cpu_kernel"))
                {
                    *abort_flag = 1u;
                    s_wait_ok = 0;
                    break;
                }
            }
        }
        __syncthreads();
        cpu_seen = s_cpu_seen;
        return s_wait_ok != 0;
    };

    if (send_dir)
    {
        __shared__ u32 cc;
        if (t == 0)
            cc = rtc_ldg_acquire_sys_u32(ctx->cpusum_stage_device + this_device * PG_REDUCE_STAGE_STRIDE);
        __syncthreads();
        u32 stage0 = cc & 0x7fffffffu;

        for (int i = 0; i < num_iter; ++i)
        {
            u32 stage = (stage0 + (u32) i) & 0x7fffffffu;
            if (contributor)
            {
                if (i >= (int) max_buf_stages)
                    if (!wait_cpu(((stage0 + (u32) (i - (int) max_buf_stages)) & 0x7fffffffu) + 1u)) break;
                arc_wire_send<DTYPE>(dev_ptr((u32) i), dev_ptr_end((u32) i), host_ptr(this_device, stage), lane, stride);
            }
            u32 next = (stage + 1u) & 0x7fffffffu;
            if (!contributor) next |= 0x80000000u;
            __syncthreads();
            if (t == 0)
                rtc_stg_release_sys_u32(
                    ctx->cpusum_stage_device_mb + (this_device * PG_CPUREDUCE_MB_BLOCKS + sub) * PG_REDUCE_STAGE_STRIDE,
                    next);
            if (*abort_flag) break;
        }
        if (sub == 0 && t == 0)
            rtc_stg_release_sys_u32(ctx->cpusum_stage_device + this_device * PG_REDUCE_STAGE_STRIDE,
                                    (stage0 + (u32) num_iter) & 0x7fffffffu);
    }
    else
    {
        __shared__ u32 cc;
        if (t == 0)
            cc = rtc_ldg_acquire_sys_u32(ctx->cpusum_stage_recv + this_device * PG_REDUCE_STAGE_STRIDE);
        __syncthreads();
        u32 stage0 = cc & 0x7fffffffu;

        for (int i = 0; i < num_iter; ++i)
        {
            u32 stage = (stage0 + (u32) i) & 0x7fffffffu;
            if (!wait_cpu(stage + 1u)) break;
            arc_wire_recv<DTYPE>(host_ptr(PG_MAX_DEVICES, stage), dev_ptr((u32) i), dev_ptr_end((u32) i), lane, stride);
            __syncthreads();
            if (t == 0 && ((i & 3) == 3 || i == num_iter - 1))
                rtc_stg_release_sys_u32(
                    ctx->cpusum_stage_recv_mb + (this_device * PG_CPUREDUCE_MB_BLOCKS + sub) * PG_REDUCE_STAGE_STRIDE,
                    (stage + 1u) & 0x7fffffffu);
            if (*abort_flag) break;
        }
        if (sub == 0 && t == 0)
            rtc_stg_release_sys_u32(ctx->cpusum_stage_recv + this_device * PG_REDUCE_STAGE_STRIDE,
                                    (stage0 + (u32) num_iter) & 0x7fffffffu);
    }
}

#else // KERNEL_KIND == 7

extern "C" __global__ __launch_bounds__(1024)
void pg_all_reduce_cpu_single_rtc
(
    RtcPGContext* __restrict__ ctx,
    int this_device,
    u8* __restrict__ data_ptr,
    u8* __restrict__ shbuf_ptr,
    u64 data_size,
    u64 shbuf_size,
    int contributor,
    u32* abort_flag
)
{
    constexpr int DTYPE = K_DTYPE;
    const u32 buf_slot_size = (u32) ((shbuf_size / (PG_MAX_DEVICES + 1) / 1024u) * 1024u);
    const u32 max_buf_stages = (u32) (buf_slot_size / PG_CPUREDUCE_CHUNK_SIZE);
    int t = threadIdx.x;

    __shared__ u32 s_stage;
    if (t == 0)
        s_stage = rtc_ldg_acquire_sys_u32(ctx->cpusum_stage_device + this_device * PG_REDUCE_STAGE_STRIDE) & 0x7fffffffu;
    __syncthreads();
    u32 stage = s_stage;

    if (contributor)
    {
        u8* dst = shbuf_ptr + (u64) buf_slot_size * (u64) this_device + (u64) (stage % max_buf_stages) * PG_CPUREDUCE_CHUNK_SIZE;
        arc_wire_send<DTYPE>(data_ptr, data_ptr + data_size, dst, t, PG_NUM_THREADS);
    }

    u32 target = (stage + 1u) & 0x7fffffffu;
    u32 next = contributor ? target : (target | 0x80000000u);
    __syncthreads();
    if (t == 0)
    {
        rtc_stg_release_sys_u32(ctx->cpusum_stage_device + this_device * PG_REDUCE_STAGE_STRIDE, next);
        u32 spins = 0u;
        u32 sleep = PG_SYNC_MIN_SLEEP;
        u64 deadline = 0ull;
        while (true)
        {
            u32 ep = rtc_ldg_acquire_sys_u32(&ctx->cpusum_stage_cpu);
            if (ep >= target) break;
            if (spins < 256u)
            {
                ++spins;
                rtc_nanosleep(32u);
            }
            else
            {
                if (!deadline) deadline = pg_sync_deadline();
                rtc_nanosleep(sleep);
                if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
                else if (pg_check_timeout_dev(ctx, deadline, "pg_all_reduce_cpu_single_kernel"))
                {
                    *abort_flag = 1u;
                    break;
                }
            }
        }
    }
    __syncthreads();
    if (*abort_flag) return;

    const u8* src = shbuf_ptr + (u64) buf_slot_size * (u64) PG_MAX_DEVICES + (u64) (stage % max_buf_stages) * PG_CPUREDUCE_CHUNK_SIZE;
    arc_wire_recv<DTYPE>(src, data_ptr, data_ptr + data_size, t, PG_NUM_THREADS);

    __syncthreads();
    if (t == 0)
        rtc_stg_release_sys_u32(ctx->cpusum_stage_recv + this_device * PG_REDUCE_STAGE_STRIDE, target);
}

#endif

#else // KERNEL_KIND == 8 || KERNEL_KIND == 9

template <int DTYPE>
RTC_INLINE uint4 direct_pack_u4(const u8* data, int i)
{
    if constexpr (DTYPE == PARCK_MODE_FLOAT)
    {
        const uint4* d4 = (const uint4*) data;
        uint4 v0 = d4[2 * i];
        uint4 v1 = d4[2 * i + 1];
        return uint4{
            ((v0.y + 0x8000u) & 0xffff0000u) | ((v0.x + 0x8000u) >> 16),
            ((v0.w + 0x8000u) & 0xffff0000u) | ((v0.z + 0x8000u) >> 16),
            ((v1.y + 0x8000u) & 0xffff0000u) | ((v1.x + 0x8000u) >> 16),
            ((v1.w + 0x8000u) & 0xffff0000u) | ((v1.z + 0x8000u) >> 16)
        };
    }
    else
    {
        return ((const uint4*) data)[i];
    }
}

template <int DTYPE>
RTC_INLINE void direct_unpack_8f(uint4 p, float out[8])
{
    if constexpr (DTYPE == PARCK_MODE_HALF)
    {
        float2 f0 = rtc_h2_to_f2(rtc_h2_from_u32(p.x));
        float2 f1 = rtc_h2_to_f2(rtc_h2_from_u32(p.y));
        float2 f2 = rtc_h2_to_f2(rtc_h2_from_u32(p.z));
        float2 f3 = rtc_h2_to_f2(rtc_h2_from_u32(p.w));
        out[0] = f0.x; out[1] = f0.y;
        out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y;
        out[6] = f3.x; out[7] = f3.y;
    }
    else
    {
        out[0] = rtc_int_as_float((i32) (p.x << 16));
        out[1] = rtc_int_as_float((i32) (p.x & 0xffff0000u));
        out[2] = rtc_int_as_float((i32) (p.y << 16));
        out[3] = rtc_int_as_float((i32) (p.y & 0xffff0000u));
        out[4] = rtc_int_as_float((i32) (p.z << 16));
        out[5] = rtc_int_as_float((i32) (p.z & 0xffff0000u));
        out[6] = rtc_int_as_float((i32) (p.w << 16));
        out[7] = rtc_int_as_float((i32) (p.w & 0xffff0000u));
    }
}

template <int DTYPE>
RTC_INLINE void direct_round_wire_8f(float acc[8])
{
    if constexpr (DTYPE == PARCK_MODE_HALF)
    {
        RTC_UNROLL
        for (int k = 0; k < 8; ++k)
            acc[k] = rtc_h_to_f(rtc_f_to_h(acc[k]));
    }
    else
    {
        RTC_UNROLL
        for (int k = 0; k < 8; ++k)
            acc[k] = rtc_int_as_float((i32) (((u32) rtc_float_as_int(acc[k]) + 0x8000u) & 0xffff0000u));
    }
}

template <int DTYPE>
RTC_INLINE void direct_store_8f(u8* data, int i, const float acc[8])
{
    if constexpr (DTYPE == PARCK_MODE_FLOAT)
    {
        uint4* d4 = (uint4*) data;
        d4[2 * i] = uint4{
            ((u32) rtc_float_as_int(acc[0]) + 0x8000u) & 0xffff0000u,
            ((u32) rtc_float_as_int(acc[1]) + 0x8000u) & 0xffff0000u,
            ((u32) rtc_float_as_int(acc[2]) + 0x8000u) & 0xffff0000u,
            ((u32) rtc_float_as_int(acc[3]) + 0x8000u) & 0xffff0000u
        };
        d4[2 * i + 1] = uint4{
            ((u32) rtc_float_as_int(acc[4]) + 0x8000u) & 0xffff0000u,
            ((u32) rtc_float_as_int(acc[5]) + 0x8000u) & 0xffff0000u,
            ((u32) rtc_float_as_int(acc[6]) + 0x8000u) & 0xffff0000u,
            ((u32) rtc_float_as_int(acc[7]) + 0x8000u) & 0xffff0000u
        };
    }
    else if constexpr (DTYPE == PARCK_MODE_HALF)
    {
        ((uint4*) data)[i] = uint4{
            rtc_u32_from_h2(rtc_f2_to_h2(acc[0], acc[1])),
            rtc_u32_from_h2(rtc_f2_to_h2(acc[2], acc[3])),
            rtc_u32_from_h2(rtc_f2_to_h2(acc[4], acc[5])),
            rtc_u32_from_h2(rtc_f2_to_h2(acc[6], acc[7]))
        };
    }
    else
    {
        ((uint4*) data)[i] = uint4{
            ((((u32) rtc_float_as_int(acc[1]) + 0x8000u) & 0xffff0000u) | (((u32) rtc_float_as_int(acc[0]) + 0x8000u) >> 16)),
            ((((u32) rtc_float_as_int(acc[3]) + 0x8000u) & 0xffff0000u) | (((u32) rtc_float_as_int(acc[2]) + 0x8000u) >> 16)),
            ((((u32) rtc_float_as_int(acc[5]) + 0x8000u) & 0xffff0000u) | (((u32) rtc_float_as_int(acc[4]) + 0x8000u) >> 16)),
            ((((u32) rtc_float_as_int(acc[7]) + 0x8000u) & 0xffff0000u) | (((u32) rtc_float_as_int(acc[6]) + 0x8000u) >> 16))
        };
    }
}

template <int NRANKS>
RTC_INLINE u32 direct_sync_peers
(
    RtcPGContext* __restrict__ ctx,
    int rank,
    u32 stage,
    int contributor,
    u32* abort_flag
)
{
    u32 target = (stage + 1u) & 0x7fffffffu;
    u32 pub = contributor ? target : (target | 0x80000000u);
    rtc_stg_release_sys_u32(ctx->direct_stage_rank + rank * PG_REDUCE_STAGE_STRIDE, pub);

    u32 cmask = contributor ? (1u << rank) : 0u;
    RTC_UNROLL
    for (int r = 0; r < NRANKS; ++r)
    {
        if (r == rank) continue;
        u32 spins = 0u;
        u32 sleep = PG_SYNC_MIN_SLEEP;
        u64 deadline = 0ull;
        u32 fv = 0u;
        while (true)
        {
            fv = rtc_ldg_acquire_sys_u32(ctx->direct_stage_rank + r * PG_REDUCE_STAGE_STRIDE);
            if ((fv & 0x7fffffffu) >= target) break;
            if (spins < 256u)
            {
                ++spins;
                rtc_nanosleep(32u);
            }
            else
            {
                if (!deadline) deadline = pg_sync_deadline();
                rtc_nanosleep(sleep);
                if (sleep < PG_SYNC_MAX_SLEEP) sleep <<= 1;
                else if (pg_check_timeout_dev(ctx, deadline, "pg_all_reduce_direct"))
                {
                    *abort_flag = 1u;
                    return 0u;
                }
            }
        }
        if ((fv & 0x80000000u) == 0u) cmask |= (1u << r);
    }
    return cmask;
}

#if KERNEL_KIND == 8

extern "C" __global__ __launch_bounds__(1024)
void pg_all_reduce_direct_rtc
(
    RtcPGContext* __restrict__ ctx,
    u8* __restrict__ shbuf_ptr,
    u8* __restrict__ data_ptr,
    int n8,
    int rank,
    u32 stage,
    int contributor,
    u32* abort_flag
)
{
    constexpr int DTYPE = K_DTYPE;
    constexpr int NRANKS = K_NRANKS;
    int t = threadIdx.x;
    u32 slot = stage & (PG_DIRECT_REDUCE_SLOTS - 1u);
    uint4* my_dst = (uint4*) (shbuf_ptr + (u64) ((u32) rank * PG_DIRECT_REDUCE_SLOTS + slot) * PG_DIRECT_REDUCE_SLOT_B);

    uint4 cached_pack{0u, 0u, 0u, 0u};
    if (contributor)
    {
        if (n8 <= PG_NUM_THREADS)
        {
            if (t < n8)
            {
                cached_pack = direct_pack_u4<DTYPE>(data_ptr, t);
                my_dst[t] = cached_pack;
            }
        }
        else
        {
            for (int i = t; i < n8; i += PG_NUM_THREADS)
                my_dst[i] = direct_pack_u4<DTYPE>(data_ptr, i);
        }
    }
    __syncthreads();

    __shared__ u32 s_cmask;
    if (t == 0)
        s_cmask = direct_sync_peers<NRANKS>(ctx, rank, stage, contributor, abort_flag);
    __syncthreads();
    if (*abort_flag) return;
    u32 cmask = s_cmask;

    for (int i = t; i < n8; i += PG_NUM_THREADS)
    {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        bool first = true;
        RTC_UNROLL
        for (int r = 0; r < NRANKS; ++r)
        {
            if (!(cmask & (1u << r))) continue;
            uint4 p;
            if (r == rank)
                p = (n8 <= PG_NUM_THREADS) ? cached_pack : direct_pack_u4<DTYPE>(data_ptr, i);
            else
            {
                const uint4* peer_src = (const uint4*) (shbuf_ptr + (u64) ((u32) r * PG_DIRECT_REDUCE_SLOTS + slot) * PG_DIRECT_REDUCE_SLOT_B);
                p = peer_src[i];
            }
            float vals[8];
            direct_unpack_8f<DTYPE>(p, vals);
            if (first)
            {
                RTC_UNROLL
                for (int k = 0; k < 8; ++k) acc[k] = vals[k];
                first = false;
            }
            else
            {
                RTC_UNROLL
                for (int k = 0; k < 8; ++k) acc[k] += vals[k];
            }
        }
        direct_store_8f<DTYPE>(data_ptr, i, acc);
    }
}

#else // KERNEL_KIND == 9

extern "C" __global__ __launch_bounds__(1024)
void pg_all_reduce_direct_resid_rmsnorm_rtc
(
    RtcPGContext* __restrict__ ctx,
    u8* __restrict__ shbuf_ptr,
    const u8* __restrict__ partial_y,
    u8* __restrict__ residual_x,
    const u8* __restrict__ norm_w,
    u8* __restrict__ y_norm,
    int rows,
    int dim,
    float eps,
    float constant_bias,
    float constant_scale,
    int res_fp16,
    int w_mode,
    int out_fp32,
    int rank,
    u32 stage,
    int contributor,
    u32* abort_flag
)
{
    constexpr int PY_DTYPE = K_DTYPE;
    constexpr int NRANKS = K_NRANKS;
    int t = threadIdx.x;
    int d8 = dim >> 3;
    int n8 = rows * d8;
    u32 slot = stage & (PG_DIRECT_REDUCE_SLOTS - 1u);
    uint4* my_dst = (uint4*) (shbuf_ptr + (u64) ((u32) rank * PG_DIRECT_REDUCE_SLOTS + slot) * PG_DIRECT_REDUCE_SLOT_B);

    uint4 cached_pack{0u, 0u, 0u, 0u};
    if (contributor)
    {
        if (n8 <= PG_NUM_THREADS)
        {
            if (t < n8)
            {
                cached_pack = direct_pack_u4<PY_DTYPE>(partial_y, t);
                my_dst[t] = cached_pack;
            }
        }
        else
        {
            for (int i = t; i < n8; i += PG_NUM_THREADS)
                my_dst[i] = direct_pack_u4<PY_DTYPE>(partial_y, i);
        }
    }
    __syncthreads();

    __shared__ u32 s_cmask;
    if (t == 0)
        s_cmask = direct_sync_peers<NRANKS>(ctx, rank, stage, contributor, abort_flag);
    __syncthreads();
    if (*abort_flag) return;
    u32 cmask = s_cmask;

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
            u64 row_off = (u64) row * (u64) dim;
            int iter = 0;
            for (int j = local_t; j < d8; j += row_threads, ++iter)
            {
                int i = row * d8 + j;
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                bool first = true;
                RTC_UNROLL
                for (int r = 0; r < NRANKS; ++r)
                {
                    if (!(cmask & (1u << r))) continue;
                    uint4 p;
                    if (r == rank)
                        p = (n8 <= PG_NUM_THREADS && i == t) ? cached_pack : direct_pack_u4<PY_DTYPE>(partial_y, i);
                    else
                    {
                        const uint4* peer_src = (const uint4*) (shbuf_ptr + (u64) ((u32) r * PG_DIRECT_REDUCE_SLOTS + slot) * PG_DIRECT_REDUCE_SLOT_B);
                        p = peer_src[i];
                    }
                    float vals[8];
                    direct_unpack_8f<PY_DTYPE>(p, vals);
                    if (first)
                    {
                        RTC_UNROLL
                        for (int k = 0; k < 8; ++k) acc[k] = vals[k];
                        first = false;
                    }
                    else
                    {
                        RTC_UNROLL
                        for (int k = 0; k < 8; ++k) acc[k] += vals[k];
                    }
                }
                direct_round_wire_8f<PY_DTYPE>(acc);

                float xv[8];
                if (res_fp16)
                {
                    uint4 rv = ((const uint4*) ((const rtc_half*) residual_x + row_off))[j];
                    float2 f0 = rtc_h2_to_f2(rtc_h2_from_u32(rv.x));
                    float2 f1 = rtc_h2_to_f2(rtc_h2_from_u32(rv.y));
                    float2 f2 = rtc_h2_to_f2(rtc_h2_from_u32(rv.z));
                    float2 f3 = rtc_h2_to_f2(rtc_h2_from_u32(rv.w));
                    rtc_half2 h0 = rtc_f2_to_h2(f0.x + acc[0], f0.y + acc[1]);
                    rtc_half2 h1 = rtc_f2_to_h2(f1.x + acc[2], f1.y + acc[3]);
                    rtc_half2 h2 = rtc_f2_to_h2(f2.x + acc[4], f2.y + acc[5]);
                    rtc_half2 h3 = rtc_f2_to_h2(f3.x + acc[6], f3.y + acc[7]);
                    ((uint4*) ((rtc_half*) residual_x + row_off))[j] = uint4{
                        rtc_u32_from_h2(h0), rtc_u32_from_h2(h1), rtc_u32_from_h2(h2), rtc_u32_from_h2(h3)
                    };
                    float2 r0 = rtc_h2_to_f2(h0);
                    float2 r1 = rtc_h2_to_f2(h1);
                    float2 r2 = rtc_h2_to_f2(h2);
                    float2 r3 = rtc_h2_to_f2(h3);
                    xv[0] = r0.x; xv[1] = r0.y; xv[2] = r1.x; xv[3] = r1.y;
                    xv[4] = r2.x; xv[5] = r2.y; xv[6] = r3.x; xv[7] = r3.y;
                }
                else
                {
                    float4* rx4 = (float4*) ((float*) residual_x + row_off);
                    float4 r0 = rx4[2 * j];
                    float4 r1 = rx4[2 * j + 1];
                    xv[0] = r0.x + acc[0]; xv[1] = r0.y + acc[1];
                    xv[2] = r0.z + acc[2]; xv[3] = r0.w + acc[3];
                    xv[4] = r1.x + acc[4]; xv[5] = r1.y + acc[5];
                    xv[6] = r1.z + acc[6]; xv[7] = r1.w + acc[7];
                    rx4[2 * j]     = float4{xv[0], xv[1], xv[2], xv[3]};
                    rx4[2 * j + 1] = float4{xv[4], xv[5], xv[6], xv[7]};
                }

                RTC_UNROLL
                for (int k = 0; k < 8; ++k)
                {
                    sq = fmaf(xv[k], xv[k], sq);
                    if (keep_reg) cached_x[iter][k] = xv[k];
                }
            }
        }

        RTC_UNROLL
        for (int off = 16; off > 0; off >>= 1)
            sq += rtc_shfl_xor(sq, off);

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
            float rmf = rsqrtf(rsum / (float) dim + eps) * constant_scale;
            u64 row_off = (u64) row * (u64) dim;
            int iter = 0;
            for (int j = local_t; j < d8; j += row_threads, ++iter)
            {
                float xv[8];
                if (keep_reg)
                {
                    RTC_UNROLL
                    for (int k = 0; k < 8; ++k) xv[k] = cached_x[iter][k];
                }
                else if (res_fp16)
                {
                    uint4 rv = ((const uint4*) ((const rtc_half*) residual_x + row_off))[j];
                    float2 f0 = rtc_h2_to_f2(rtc_h2_from_u32(rv.x));
                    float2 f1 = rtc_h2_to_f2(rtc_h2_from_u32(rv.y));
                    float2 f2 = rtc_h2_to_f2(rtc_h2_from_u32(rv.z));
                    float2 f3 = rtc_h2_to_f2(rtc_h2_from_u32(rv.w));
                    xv[0] = f0.x; xv[1] = f0.y; xv[2] = f1.x; xv[3] = f1.y;
                    xv[4] = f2.x; xv[5] = f2.y; xv[6] = f3.x; xv[7] = f3.y;
                }
                else
                {
                    const float4* rx4 = (const float4*) ((const float*) residual_x + row_off);
                    float4 r0 = rx4[2 * j];
                    float4 r1 = rx4[2 * j + 1];
                    xv[0] = r0.x; xv[1] = r0.y; xv[2] = r0.z; xv[3] = r0.w;
                    xv[4] = r1.x; xv[5] = r1.y; xv[6] = r1.z; xv[7] = r1.w;
                }

                if (w_mode == 1)
                {
                    uint4 wv = ((const uint4*) norm_w)[j];
                    float2 f0 = rtc_h2_to_f2(rtc_h2_from_u32(wv.x));
                    float2 f1 = rtc_h2_to_f2(rtc_h2_from_u32(wv.y));
                    float2 f2 = rtc_h2_to_f2(rtc_h2_from_u32(wv.z));
                    float2 f3 = rtc_h2_to_f2(rtc_h2_from_u32(wv.w));
                    float w[8] = {
                        f0.x + constant_bias, f0.y + constant_bias,
                        f1.x + constant_bias, f1.y + constant_bias,
                        f2.x + constant_bias, f2.y + constant_bias,
                        f3.x + constant_bias, f3.y + constant_bias
                    };
                    RTC_UNROLL
                    for (int k = 0; k < 8; ++k) xv[k] = xv[k] * w[k] * rmf;
                }
                else if (w_mode == 2)
                {
                    uint4 wv = ((const uint4*) norm_w)[j];
                    float w[8] = {
                        rtc_int_as_float((i32) (wv.x << 16)) + constant_bias,
                        rtc_int_as_float((i32) (wv.x & 0xffff0000u)) + constant_bias,
                        rtc_int_as_float((i32) (wv.y << 16)) + constant_bias,
                        rtc_int_as_float((i32) (wv.y & 0xffff0000u)) + constant_bias,
                        rtc_int_as_float((i32) (wv.z << 16)) + constant_bias,
                        rtc_int_as_float((i32) (wv.z & 0xffff0000u)) + constant_bias,
                        rtc_int_as_float((i32) (wv.w << 16)) + constant_bias,
                        rtc_int_as_float((i32) (wv.w & 0xffff0000u)) + constant_bias
                    };
                    RTC_UNROLL
                    for (int k = 0; k < 8; ++k) xv[k] = xv[k] * w[k] * rmf;
                }
                else
                {
                    RTC_UNROLL
                    for (int k = 0; k < 8; ++k) xv[k] = xv[k] * rmf;
                }

                if (out_fp32)
                {
                    float4* yo4 = (float4*) ((float*) y_norm + row_off);
                    yo4[2 * j]     = float4{xv[0], xv[1], xv[2], xv[3]};
                    yo4[2 * j + 1] = float4{xv[4], xv[5], xv[6], xv[7]};
                }
                else
                {
                    ((uint4*) ((rtc_half*) y_norm + row_off))[j] = uint4{
                        rtc_u32_from_h2(rtc_f2_to_h2(xv[0], xv[1])),
                        rtc_u32_from_h2(rtc_f2_to_h2(xv[2], xv[3])),
                        rtc_u32_from_h2(rtc_f2_to_h2(xv[4], xv[5])),
                        rtc_u32_from_h2(rtc_f2_to_h2(xv[6], xv[7]))
                    };
                }
            }
        }

        if (warps_per_row > 1 && row_base + row_groups < rows)
            __syncthreads();
    }
}

#endif
#endif

// ============================================================================================
// KERNEL_KIND 10 & 11: MoE CPU-handoff fallback flag write / wait kernels
// ============================================================================================

#elif KERNEL_KIND == 10

extern "C" __global__ __launch_bounds__(1)
void moe_flag_write_rtc(void* flag, u64 value)
{
#if K_BITS == 64
    rtc_stg_release_sys_u64((u64*) flag, value);
#else
    rtc_stg_release_sys_u32((u32*) flag, (u32) value);
#endif
}

#elif KERNEL_KIND == 11

static constexpr u64 MOE_WAIT_TIMEOUT_NS = 30000000000ull;
static constexpr u32 MOE_SLEEP_MIN       = 64u;
static constexpr u32 MOE_SLEEP_MAX       = 2048u;

extern "C" __global__ __launch_bounds__(1)
void moe_flag_wait_rtc(void* flag, u64 value, u32* abort_flag)
{
    u32 sleep = MOE_SLEEP_MIN;
    u64 waited = 0ull;
    while (true)
    {
#if K_BITS == 64
        if (rtc_ldg_acquire_sys_u64((const u64*) flag) >= value) return;
#else
        u32 v = rtc_ldg_acquire_sys_u32((const u32*) flag);
        if ((i32) (v - (u32) value) >= 0) return;
#endif
        rtc_nanosleep(sleep);
        waited += (u64) sleep;
        if (sleep < MOE_SLEEP_MAX) sleep <<= 1;
        if (waited > MOE_WAIT_TIMEOUT_NS)
        {
            rtc_stg_release_sys_u32(abort_flag, 1u);
            return;
        }
    }
}

#else
    #error "Invalid KERNEL_KIND"
#endif
