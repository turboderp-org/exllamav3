// Pure-C++ host launcher and CPU helper loop for CPU-assisted and direct GPU-SHM all-reduce.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/parallel.cuh.

#include "all_reduce.cuh"
#include "context.cuh"
#include "all_reduce_cpu_avx2.h"
#include "../avx2_target.h"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include "../util.h"
#include "../rtc_kernel.h"

#ifndef __linux__
#include <intrin.h>
#endif

namespace {

constexpr int PARCK_MODE_FLOAT = 0;
constexpr int PARCK_MODE_HALF  = 1;
constexpr int PARCK_MODE_BF16  = 2;

}  // namespace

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

void push_reduce_job_end(PGContext* ctx)
{
    push_reduce_job(ctx, 0, 0, 0);
}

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

    const auto first_wait = std::chrono::seconds(600);
    const auto in_pass_wait = std::chrono::seconds(SYNC_TIMEOUT * 45);
    bool first = true;

    while (true)
    {
        const auto deadline = std::chrono::steady_clock::now() + (first ? first_wait : in_pass_wait);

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
                #if defined(__aarch64__) || defined(__arm__)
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
                printf(" ## CPU reduce wait timeout");
                TORCH_CHECK(false, "CPU reduce wait timeout");
            }
        }

        if (current_job.data_size == 0)
            return;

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

void end_cpu_reduce_jobs(uintptr_t ctx_ptr)
{
    PGContext* ctx = (PGContext*) ctx_ptr;
    push_reduce_job_end(ctx);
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
    for (int i : devices) device_mask |= (1u << i);

    uint8_t* data_ptr = (uint8_t*) tensor.data_ptr();
    uint8_t* shbuf_ptr = (uint8_t*) shbuf_dev;
    size_t cpu_data_size = (size_t) tensor.numel() * 2;
    uint64_t device_data_size = (uint64_t) tensor.numel() * (uint64_t) tensor.element_size();

    TORCH_CHECK(cpu_data_size % 16 == 0, "data_size must be multiple of 16");
    TORCH_CHECK(tensor.dtype() == at::kFloat || tensor.dtype() == at::kHalf || tensor.dtype() == at::kBFloat16,
                "pg_all_reduce_cpu: Unknown dtype");

    if (!tensor.numel()) return;

    static const bool no_fp16_wire = [] { const char* e = getenv("EXL3_TP_NO_FP16_WIRE"); return e && strcmp(e, "0") != 0; }();
    bool fp16_wire = tensor.dtype() == at::kHalf && !no_fp16_wire && is_f16c_supported();
    uint32_t wire_dtype = fp16_wire ? REDUCE_WIRE_FP16 : REDUCE_WIRE_BF16;
    if (fp16_wire)
    {
        static const bool trace_wire = [] { const char* e = getenv("EXL3_TP_TRACE_WIRE"); return e && strcmp(e, "0") != 0; }();
        static bool logged = false;
        if (!logged && trace_wire) { logged = true; printf(" -- all_reduce: fp16 wire active\n"); }
    }

    int k_dtype = PARCK_MODE_BF16;
    if (tensor.dtype() == at::kFloat) k_dtype = PARCK_MODE_FLOAT;
    else if (tensor.dtype() == at::kHalf && !fp16_wire) k_dtype = PARCK_MODE_HALF;

    void* ctx_p = (void*) ctx_dev;
    uint64_t shbuf_sz = (uint64_t) shbuf_size;
    int contrib_i = contributor ? 1 : 0;
    uint32_t* abort_p = (uint32_t*) abort_flag.data_ptr();

    if (cpu_data_size <= CPUREDUCE_CHUNK_SIZE)
    {
        char key[48];
        snprintf(key, sizeof(key), "pg_ar_cpu_s_d%d", k_dtype);
        auto k = rtc_get_or_compile(
            this_device,
            key,
            {"rtc_kernels/parallel.cuh"},
            "pg_all_reduce_cpu_single_rtc",
            {
                {"KERNEL_KIND", "7"},
                {"K_DTYPE",     std::to_string(k_dtype)},
            },
            {},
            NUM_THREADS, 1, 1,
            0
        );
        void* args[] = { &ctx_p, &this_device, &data_ptr, &shbuf_ptr, &device_data_size, &shbuf_sz, &contrib_i, &abort_p };
        k->launch(1, 1, 1, args, stream);
    }
    else
    {
        const uint32_t buf_slot_size = (uint32_t) ((shbuf_size / (MAX_DEVICES + 1) / 1024) * 1024);
        TORCH_CHECK(buf_slot_size / CPUREDUCE_CHUNK_SIZE >= 4,
                    "R buffer too small for the multi-chunk reduce pipeline (need >= 4 stages per slot)");

        char key[48];
        snprintf(key, sizeof(key), "pg_ar_cpu_m_d%d", k_dtype);
        auto k = rtc_get_or_compile(
            this_device,
            key,
            {"rtc_kernels/parallel.cuh"},
            "pg_all_reduce_cpu_rtc",
            {
                {"KERNEL_KIND", "6"},
                {"K_DTYPE",     std::to_string(k_dtype)},
            },
            {},
            NUM_THREADS, 1, 1,
            0
        );
        void* args[] = {
            &ctx_p, &device_mask, &this_device, &master_device,
            &data_ptr, &shbuf_ptr, &device_data_size, &shbuf_sz, &contrib_i, &abort_p
        };
        k->launch_cooperative(2 * CPUREDUCE_MB_BLOCKS, 1, 1, args, stream);
    }

    if (is_master)
        push_reduce_job((PGContext*) ctx, cpu_data_size, device_mask, wire_dtype);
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

    const size_t numel = (size_t) tensor.numel();
    if (!numel) return;
    TORCH_CHECK(numel % 8 == 0, "pg_all_reduce_direct: numel must be multiple of 8");
    TORCH_CHECK(numel * 2 <= DIRECT_REDUCE_SLOT_BYTES, "pg_all_reduce_direct: payload exceeds slot size");
    TORCH_CHECK(world_size >= 2 && world_size <= 4, "pg_all_reduce_direct: unsupported world_size");

    int k_dtype = -1;
    if (tensor.dtype() == at::kFloat) k_dtype = PARCK_MODE_FLOAT;
    else if (tensor.dtype() == at::kHalf) k_dtype = PARCK_MODE_HALF;
    else if (tensor.dtype() == at::kBFloat16) k_dtype = PARCK_MODE_BF16;
    else TORCH_CHECK(false, "pg_all_reduce_direct: Unknown dtype");

    char key[48];
    snprintf(key, sizeof(key), "pg_ar_dir_d%d_n%d", k_dtype, world_size);
    auto k = rtc_get_or_compile(
        this_device,
        key,
        {"rtc_kernels/parallel.cuh"},
        "pg_all_reduce_direct_rtc",
        {
            {"KERNEL_KIND", "8"},
            {"K_DTYPE",     std::to_string(k_dtype)},
            {"K_NRANKS",    std::to_string(world_size)},
        },
        {},
        NUM_THREADS, 1, 1,
        0
    );

    void* ctx_p = (void*) ctx_dev;
    uint8_t* shbuf_ptr = (uint8_t*) shbuf_dev;
    uint8_t* data_ptr = (uint8_t*) tensor.data_ptr();
    int n8 = (int) (numel >> 3);
    int contrib_i = contributor ? 1 : 0;
    uint32_t* abort_p = (uint32_t*) abort_flag.data_ptr();
    void* args[] = { &ctx_p, &shbuf_ptr, &data_ptr, &n8, &rank, &stage, &contrib_i, &abort_p };
    k->launch(1, 1, 1, args, stream);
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

    const size_t numel = (size_t) partial_y.numel();
    if (!numel) return;
    int dim = (int) partial_y.size(-1);
    int rows = (int) (numel / (size_t) dim);
    TORCH_CHECK(dim % 8 == 0, "pg_all_reduce_direct_resid_rmsnorm: dim must be multiple of 8");
    TORCH_CHECK(numel * 2 <= DIRECT_REDUCE_SLOT_BYTES, "pg_all_reduce_direct_resid_rmsnorm: payload exceeds slot size");
    TORCH_CHECK(world_size >= 2 && world_size <= 4, "pg_all_reduce_direct_resid_rmsnorm: unsupported world_size");
    TORCH_CHECK(residual_x.dtype() == at::kFloat || residual_x.dtype() == at::kHalf, "bad residual_x dtype");
    TORCH_CHECK(y_norm.dtype() == at::kFloat || y_norm.dtype() == at::kHalf, "bad y_norm dtype");

    int k_dtype = -1;
    if (partial_y.dtype() == at::kFloat) k_dtype = PARCK_MODE_FLOAT;
    else if (partial_y.dtype() == at::kHalf) k_dtype = PARCK_MODE_HALF;
    else if (partial_y.dtype() == at::kBFloat16) k_dtype = PARCK_MODE_BF16;
    else TORCH_CHECK(false, "pg_all_reduce_direct_resid_rmsnorm: Unknown partial_y dtype");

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

    char key[48];
    snprintf(key, sizeof(key), "pg_ar_dir_rn_d%d_n%d", k_dtype, world_size);
    auto k = rtc_get_or_compile(
        this_device,
        key,
        {"rtc_kernels/parallel.cuh"},
        "pg_all_reduce_direct_resid_rmsnorm_rtc",
        {
            {"KERNEL_KIND", "9"},
            {"K_DTYPE",     std::to_string(k_dtype)},
            {"K_NRANKS",    std::to_string(world_size)},
        },
        {},
        NUM_THREADS, 1, 1,
        0
    );

    void* ctx_p = (void*) ctx_dev;
    uint8_t* shbuf_ptr = (uint8_t*) shbuf_dev;
    const uint8_t* py_ptr = (const uint8_t*) partial_y.data_ptr();
    uint8_t* rx_ptr = (uint8_t*) residual_x.data_ptr();
    uint8_t* yn_ptr = (uint8_t*) y_norm.data_ptr();
    int contrib_i = contributor ? 1 : 0;
    uint32_t* abort_p = (uint32_t*) abort_flag.data_ptr();
    void* args[] = {
        &ctx_p, &shbuf_ptr, &py_ptr, &rx_ptr, &w_ptr, &yn_ptr,
        &rows, &dim, &eps, &constant_bias, &constant_scale,
        &res_fp16, &w_mode, &out_fp32, &rank, &stage, &contrib_i, &abort_p
    };
    k->launch(1, 1, 1, args, stream);
}
