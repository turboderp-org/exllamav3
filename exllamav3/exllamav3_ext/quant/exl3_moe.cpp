#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "../gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "../util.h"
#include "../cuda_drv.h"
#include "../rtc_kernel.h"
#include "exl3_moe.cuh"
#include "exl3_moe_common.cuh"
#include "bits_k.cuh"
#include "exl3_devctx.cuh"

#define MOE_GATHER_MAX_TOPK 32
#define MOE_ROWS_THREADS    128

namespace {

// EXL3_MOE_TILE_N=128 keeps the N = 128 tile shape for dims that are multiples of 256 (which
// otherwise take the N = 256 instances); 0 / unset = automatic
int moe_tile_n_override()
{
    static int v = -1;
    if (v < 0)
    {
        const char* e = std::getenv("EXL3_MOE_TILE_N");
        v = e ? atoi(e) : 0;
    }
    return v;
}

const RTCKernel* get_moe_kernel_rtc(
    int device,
    int K2_gate,
    int K2_up,
    int K2_down,
    int cb,
    int m_tile,
    int n_tile,
    bool pipe,
    bool pipe_i8,
    int smem,
    bool pipe_opt = false)
{
    const int kg = K2_gate / 2, hg = K2_gate % 2;
    const int ku = K2_up   / 2, hu = K2_up   % 2;
    const int kd = K2_down / 2, hd = K2_down % 2;
    const int block_dim = EXL3_GEMM_BASE_THREADS * MOE_TILESIZE_K / 16;

    char key[160];
    snprintf(key, sizeof(key),
             "exl3_moe_rtc_g%dh%d_u%dh%d_d%dh%d_cb%d_m%d_n%d_p%d_po%d_i8%d",
             kg, hg, ku, hu, kd, hd, cb, m_tile, n_tile, pipe ? 1 : 0, pipe_opt ? 1 : 0, pipe_i8 ? 1 : 0);

    std::vector<std::pair<std::string, std::string>> defs = {
        {"KERNEL_KIND", "0"},
        {"K_GATE",      std::to_string(kg)},
        {"K_HALF_G",    std::to_string(hg)},
        {"K_UP",        std::to_string(ku)},
        {"K_HALF_U",    std::to_string(hu)},
        {"K_DOWN",      std::to_string(kd)},
        {"K_HALF_D",    std::to_string(hd)},
        {"K_CB",        std::to_string(cb)},
        {"K_MTILE",     std::to_string(m_tile)},
        {"K_NTILE",     std::to_string(n_tile)},
        {"K_PIPE",      pipe ? "1" : "0"},
        {"K_PIPE_OPT",  pipe_opt ? "1" : "0"},
        {"K_PIPE_I8",   pipe_i8 ? "1" : "0"},
    };

    return rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/exl3_moe.cuh"},
        "exl3_moe_rtc",
        defs,
        {},
        block_dim, 1, 1,
        smem
    ).get();
}

const RTCKernel* get_moe_gather_kernel_rtc(int device, bool vec, int threads)
{
    char key[64];
    snprintf(key, sizeof(key), "exl3_moe_gather_rtc_v%d_t%d", vec ? 1 : 0, threads);
    std::vector<std::pair<std::string, std::string>> defs = {
        {"KERNEL_KIND", "1"},
        {"K_VEC",       vec ? "1" : "0"},
    };
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/exl3_moe.cuh"}, "exl3_moe_gather_rtc",
        defs, {}, threads, 1, 1, 0
    ).get();
}

const RTCKernel* get_moe_rows_kernel_rtc(int device, bool padded, bool vec)
{
    const char* fn = padded ? "exl3_moe_rows_padded_rtc" : "exl3_moe_rows_rtc";
    char key[64];
    snprintf(key, sizeof(key), "%s_v%d", fn, vec ? 1 : 0);
    std::vector<std::pair<std::string, std::string>> defs = {
        {"KERNEL_KIND", padded ? "3" : "2"},
        {"K_VEC",       vec ? "1" : "0"},
    };
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/exl3_moe.cuh"}, fn,
        defs, {}, MOE_ROWS_THREADS, 1, 1, 0
    ).get();
}

#if defined(USE_ROCM)

bool rocm_is_gfx12(int device)
{
    static int cache[MAX_DEVICES];
    static bool known[MAX_DEVICES];
    if (device < 0 || device >= MAX_DEVICES) return false;
    if (known[device]) return cache[device] != 0;
    const auto* prop = at::cuda::getDeviceProperties(device);
    bool ok = (strncmp(prop->gcnArchName, "gfx12", 5) == 0);
    cache[device] = ok ? 1 : 0;
    known[device] = true;
    return ok;
}

bool rocm_has_wmma_i8(int device)
{
    static int cache[MAX_DEVICES];
    static bool known[MAX_DEVICES];
    if (device < 0 || device >= MAX_DEVICES) return false;
    if (known[device]) return cache[device] != 0;
    const auto* prop = at::cuda::getDeviceProperties(device);
    bool ok = (strncmp(prop->gcnArchName, "gfx11", 5) == 0) ||
              (strncmp(prop->gcnArchName, "gfx12", 5) == 0);
    cache[device] = ok ? 1 : 0;
    known[device] = true;
    return ok;
}

bool moe_pipe_i8_enabled(int device)
{
    const char* e = std::getenv("EXL3_ROCM_MOE_INT8");
    if (e && *e) return e[0] != '0';
    return rocm_is_gfx12(device);
}

int moe_pipe_i8_min_rows()
{
    const char* e = std::getenv("EXL3_ROCM_MOE_INT8_MIN_ROWS");
    if (e && *e)
    {
        int v = atoi(e);
        return v > 0 ? v : 1;
    }
    return 49;
}

// Dynamic LDS needed by rtc_moe_pipe and rtc_moe_pipe_i8 (matches smem_bytes in exl3_moe_inner*_rdna.cuh)
constexpr int moe_pipe_smem(int n_tile, bool pipe_opt = false)
{
    int fn = (n_tile / 16) / (EXL3_GEMM_BASE_THREADS / 32);
    int warps = (EXL3_GEMM_BASE_THREADS / 32) * (MOE_TILESIZE_K / 16);
    int bt_sets = (pipe_opt && n_tile == 128) ? 2 : 1;
    int bt_bytes = bt_sets * warps * fn * 16 * 16 * 2;
    int a_bytes  = 2 * 8 * 16 * MOE_TILESIZE_K * 2;  // max(AG * TILEBLOCKS_M) == 8 -> 16384 B
    return bt_bytes + a_bytes;
}

bool moe_pipe_opt_enabled(int device)
{
    const char* e = std::getenv("EXL3_ROCM_MOE_PIPE_OPT");
    if (e && *e) return e[0] != '0';
    return rocm_is_gfx12(device);
}

constexpr int moe_pipe_i8_smem(int n_tile)
{
    int fn = (n_tile / 16) / (EXL3_GEMM_BASE_THREADS / 32);
    int warps = (EXL3_GEMM_BASE_THREADS / 32) * (MOE_TILESIZE_K / 16);
    int bt_bytes = 2 * warps * fn * 16 * 16;
    int a_bytes  = 2 * 4 * 64 * MOE_TILESIZE_K;
    return bt_bytes + a_bytes;
}

bool moe_pipe_enabled()
{
    const char* e = std::getenv("EXL3_ROCM_MOE_PIPE");
    return !(e && e[0] == '0');
}

bool moe_half_pipe_enabled()
{
    const char* e = std::getenv("EXL3_ROCM_HALF_MOE_PIPE");
    return !(e && e[0] == '0');
}

int moe_group_width()
{
    static int v = -1;
    if (v < 0)
    {
        const char* e = std::getenv("EXL3_ROCM_MOE_GROUP");
        v = e ? atoi(e) : MOE_SMS_PER_EXPERT;
        if (v < 1) v = MOE_SMS_PER_EXPERT;
    }
    return v;
}

int moe_blocks_per_sm(const RTCKernel* kernel, int smem)
{
    static int forced = -2;
    if (forced == -2)
    {
        const char* e = std::getenv("EXL3_ROCM_MOE_BPS");
        forced = e ? atoi(e) : -1;
    }
    if (forced == 1) return 1;
    int nb = kernel->max_active_blocks_per_sm(smem);
    return MAX(1, MIN(nb, 2));
}

#endif

} // namespace

int exl3_moe_max_concurrency(int device)
{
    const Exl3DeviceGuard device_guard(device);
    int num_sms = DevCtx::instance().get_num_sms(device);
#if defined(USE_ROCM)
    int bps = 1;
    if (moe_pipe_enabled())
    {
        // Representative pipelined instance (K=2, N=256, mul1) for verified blocks/WGP
        const RTCKernel* k = get_moe_kernel_rtc(device, 4, 4, 4, 2, 16, 256, true, false, moe_pipe_smem(256));
        bps = moe_blocks_per_sm(k, moe_pipe_smem(256));
    }
    return MIN(num_sms * bps / moe_group_width(), MOE_MAX_GROUPS);
#else
    return num_sms / MOE_SMS_PER_EXPERT;
#endif
}

void exl3_moe
(
    const at::Tensor& hidden_state,
    const at::Tensor& output_state,
    const at::Tensor& expert_count,
    const at::Tensor& token_sorted,
    const at::Tensor& weight_sorted,

    const at::Tensor& temp_state_g,
    const at::Tensor& temp_state_u,
    const at::Tensor& temp_intermediate_g,
    const at::Tensor& temp_intermediate_u,

    const int act_function,

    const float K_gate,
    const float K_up,
    const float K_down,

    const at::Tensor& gate_ptrs_trellis,
    const at::Tensor& gate_ptrs_suh,
    const at::Tensor& gate_ptrs_svh,
    const at::Tensor& up_ptrs_trellis,
    const at::Tensor& up_ptrs_suh,
    const at::Tensor& up_ptrs_svh,
    const at::Tensor& down_ptrs_trellis,
    const at::Tensor& down_ptrs_suh,
    const at::Tensor& down_ptrs_svh,

    const bool gate_mcg,
    const bool gate_mul1,
    const bool up_mcg,
    const bool up_mul1,
    const bool down_mcg,
    const bool down_mul1,

    const float act_limit,
    const float act_limit2,
    const int num_active,
    const c10::optional<at::Tensor>& output_scratch,
    const c10::optional<at::Tensor>& fused_base,
    const int count_lo,
    const int count_hi,
    const int m_tile,
    const c10::optional<at::Tensor>& order
)
{
    const Exl3DeviceGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    void* _order = nullptr;
    int num_order = 0;
    if (order.has_value())
    {
        const at::Tensor& o = order.value();
        TORCH_CHECK_DTYPE(o, kInt);
        TORCH_CHECK(o.dim() == 1 && o.is_contiguous() && o.device() == hidden_state.device(),
                    "exl3_moe: order must be a contiguous 1-D int32 tensor on the layer's device");
        TORCH_CHECK(num_active == (int) o.size(0), "exl3_moe: order must name the num_active experts of this launch");
        _order = o.data_ptr();
        num_order = (int) o.size(0);
    }

    void* _output_scratch = nullptr;
    void* _fused_base = nullptr;
    if (output_scratch.has_value())
    {
        TORCH_CHECK(fused_base.has_value(), "exl3_moe: output_scratch needs fused_base");
        TORCH_CHECK_DTYPE(output_scratch.value(), kFloat);
        TORCH_CHECK_DTYPE(fused_base.value(), kLong);
        TORCH_CHECK(output_scratch.value().is_contiguous() && output_scratch.value().dim() == 2 &&
                    output_scratch.value().size(1) == hidden_state.size(1), "exl3_moe: output_scratch must be [slots, hidden]");
        _output_scratch = output_scratch.value().data_ptr();
        _fused_base = fused_base.value().data_ptr();
    }

    TORCH_CHECK_DTYPE(hidden_state, kHalf);
    TORCH_CHECK_DIM(hidden_state, 2);
    size_t bsz = hidden_state.size(0);
    size_t hidden_dim = hidden_state.size(1);

    TORCH_CHECK_DTYPE(output_state, kFloat);
    TORCH_CHECK_SHAPES_FULL(output_state, hidden_state);

    TORCH_CHECK_DTYPE(expert_count, kLong);
    TORCH_CHECK_DIM(expert_count, 1);
    TORCH_CHECK(expert_count.size(0) >= 1, "exl3_moe: expert_count must hold num_experts + 1 bins");
    size_t num_experts = expert_count.size(0) - 1;

    TORCH_CHECK_DTYPE(token_sorted, kLong);
    TORCH_CHECK_DIM(token_sorted, 1);
    TORCH_CHECK_SHAPES_FULL(token_sorted, weight_sorted);
    size_t num_experts_per_tok = bsz ? token_sorted.size(0) / bsz : 0;

    TORCH_CHECK_DTYPE(temp_state_g, kHalf);
    TORCH_CHECK_DTYPE(temp_state_u, kHalf);
    TORCH_CHECK_DIM(temp_state_g, 3);
    TORCH_CHECK_SHAPES(temp_state_g, 2, hidden_state, 1, 1);
    TORCH_CHECK_SHAPES_FULL(temp_state_g, temp_state_u);
    size_t max_tokens_per_expert = temp_state_g.size(1);
    size_t concurrency = temp_state_g.size(0);

    TORCH_CHECK_DTYPE(temp_intermediate_g, kHalf);
    TORCH_CHECK_DTYPE(temp_intermediate_u, kHalf);
    TORCH_CHECK_DIM(temp_intermediate_g, 3);
    TORCH_CHECK_DIM(temp_intermediate_u, 3);
    TORCH_CHECK_SHAPES_FULL(temp_intermediate_g, temp_intermediate_u);
    TORCH_CHECK_SHAPES(temp_intermediate_g, 1, temp_state_g, 1, 1);
    size_t intermediate_dim = temp_intermediate_g.size(2);

    TORCH_CHECK(gate_mcg == up_mcg && up_mcg == down_mcg && gate_mul1 == up_mul1 && up_mul1 == down_mul1,
                "MoE kernel: gate/up/down must share the same codebook");
    TORCH_CHECK(gate_mcg != gate_mul1, "MoE kernel: Only mcg and mul1 codebooks are supported");
    const int cb = gate_mul1 ? 2 : 1;

    const int K2_gate = k2_from_K(K_gate);
    const int K2_up   = k2_from_K(K_up);
    const int K2_down = k2_from_K(K_down);
    TORCH_CHECK(gate_mul1 || (K2_gate % 2 == 0 && K2_up % 2 == 0 && K2_down % 2 == 0),
                "exl3_moe: half-integer bitrates require the mul1 codebook");

    TORCH_CHECK_DIM(gate_ptrs_trellis, 1);
    TORCH_CHECK(gate_ptrs_trellis.size(0) == (int64_t) num_experts, "Number of gate tensors doesn't match num_experts");
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, gate_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, gate_ptrs_svh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, up_ptrs_trellis);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, up_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, up_ptrs_svh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, down_ptrs_trellis);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, down_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, down_ptrs_svh);
    TORCH_CHECK(intermediate_dim > 0, "exl3_moe: empty intermediate dimension");

    if (!bsz || !num_experts || !num_active || !max_tokens_per_expert || !hidden_dim) return;
    TORCH_CHECK(concurrency > 0, "exl3_moe: temp buffers hold no expert group");

    int device = exl3_gpu_current_device();
    int num_sms = DevCtx::instance().get_num_sms(device);
    int* locks = DevCtx::instance().get_locks(device);
    int smem_max = DevCtx::instance().get_smem_request(device);

    const int n_tile = (hidden_dim % 256 == 0 && intermediate_dim % 256 == 0 && moe_tile_n_override() != 128) ? 256 : 128;

    void* _hidden_state = hidden_state.data_ptr();
    void* _temp_state_g = temp_state_g.data_ptr();
    void* _temp_state_u = temp_state_u.data_ptr();
    void* _temp_intermediate_g = temp_intermediate_g.data_ptr();
    void* _temp_intermediate_u = temp_intermediate_u.data_ptr();
    void* _output_state = output_state.data_ptr();

    void* _gate_ptrs_trellis = gate_ptrs_trellis.data_ptr();
    void* _gate_ptrs_suh = gate_ptrs_suh.data_ptr();
    void* _gate_ptrs_svh = gate_ptrs_svh.data_ptr();
    void* _up_ptrs_trellis = up_ptrs_trellis.data_ptr();
    void* _up_ptrs_suh = up_ptrs_suh.data_ptr();
    void* _up_ptrs_svh = up_ptrs_svh.data_ptr();
    void* _down_ptrs_trellis = down_ptrs_trellis.data_ptr();
    void* _down_ptrs_suh = down_ptrs_suh.data_ptr();
    void* _down_ptrs_svh = down_ptrs_svh.data_ptr();

    void* _expert_count = expert_count.data_ptr();
    void* _token_sorted = token_sorted.data_ptr();
    void* _weight_sorted = weight_sorted.data_ptr();

    int hidden_dim_i = (int) hidden_dim;
    int intermediate_dim_i = (int) intermediate_dim;
    int num_experts_i = (int) num_experts;
    int num_experts_per_tok_i = (int) num_experts_per_tok;
    int max_tokens_per_expert_i = (int) max_tokens_per_expert;

#if defined(USE_ROCM)
    const bool any_half = ((K2_gate | K2_up | K2_down) & 1) != 0;
    const bool pipe = moe_pipe_enabled() && (!any_half || (gate_mul1 && moe_half_pipe_enabled()));
    if (pipe && m_tile > 16)
        TORCH_CHECK(max_tokens_per_expert >= (size_t) m_tile, "exl3_moe: temp buffers hold fewer rows than the tile");

    static std::map<const RTCKernel*, int> bps_cache[MAX_DEVICES];

    auto launch_rocm = [&] (const RTCKernel* k_fn, bool is_piped, int k_smem, int c_lo, int c_hi, int n_act)
    {
        int bps = 1;
        if (is_piped)
        {
            auto it = bps_cache[device].find(k_fn);
            if (it == bps_cache[device].end())
            {
                bps = moe_blocks_per_sm(k_fn, k_smem);
                bps_cache[device][k_fn] = bps;
            }
            else bps = it->second;
        }
        const int slots = num_sms * bps;
        int l_num_groups = MIN((int) concurrency, MOE_MAX_GROUPS);
        l_num_groups = MIN(l_num_groups, slots / moe_group_width());
        TORCH_CHECK(l_num_groups >= 1, "exl3_moe: no co-resident expert group fits the device");
        int l_group_size = moe_group_width();
        if (n_act > 0)
        {
            l_num_groups = MIN(l_num_groups, n_act);
            l_group_size = MIN(slots / l_num_groups, MOE_MAX_SMS_PER_EXPERT);
        }

        void* kernelArgs[] =
        {
            &_hidden_state,
            &_temp_state_g,
            &_temp_state_u,
            &_temp_intermediate_g,
            &_temp_intermediate_u,
            &_output_state,
            &_gate_ptrs_trellis,
            &_gate_ptrs_suh,
            &_gate_ptrs_svh,
            &_up_ptrs_trellis,
            &_up_ptrs_suh,
            &_up_ptrs_svh,
            &_down_ptrs_trellis,
            &_down_ptrs_suh,
            &_down_ptrs_svh,
            &_expert_count,
            &_token_sorted,
            &_weight_sorted,
            (void*) &hidden_dim_i,
            (void*) &intermediate_dim_i,
            (void*) &num_experts_i,
            (void*) &num_experts_per_tok_i,
            (void*) &max_tokens_per_expert_i,
            (void*) &l_num_groups,
            (void*) &act_limit,
            (void*) &act_limit2,
            (void*) &act_function,
            (void*) &K2_gate,
            (void*) &K2_up,
            (void*) &K2_down,
            (void*) &locks,
            &_output_scratch,
            &_fused_base,
            (void*) &c_lo,
            (void*) &c_hi,
            &_order,
            (void*) &num_order
        };

        k_fn->set_max_dynamic_smem((size_t) smem_max);
        k_fn->launch(l_group_size, 1, l_num_groups, kernelArgs, stream, k_smem);
    };

    const bool all_i8_rates = (K2_gate <= 10 && K2_up <= 10 && K2_down <= 10);
    const bool pipe_opt = pipe && n_tile == 128 && !any_half && moe_pipe_opt_enabled(device);
    const bool pipe_i8_avail =
        pipe && gate_mul1 && all_i8_rates &&
        rocm_has_wmma_i8(device) && moe_pipe_i8_enabled(device);
    const int i8_min = moe_pipe_i8_min_rows();
    const int fp16_smem = pipe ? moe_pipe_smem(n_tile, pipe_opt) : smem_max;

    if (pipe_i8_avail && count_hi >= i8_min && bsz >= (size_t) i8_min && (count_lo >= i8_min || !_order))
    {
        const int smem_i8 = moe_pipe_i8_smem(n_tile);
        const RTCKernel* kernel_i8 = get_moe_kernel_rtc(
            device, K2_gate, K2_up, K2_down, cb, 16, n_tile, false, true, smem_i8);
        if (count_lo >= i8_min)
        {
            launch_rocm(kernel_i8, true, smem_i8, count_lo, count_hi, num_active);
        }
        else
        {
            const RTCKernel* kernel_fp16 = get_moe_kernel_rtc(
                device, K2_gate, K2_up, K2_down, cb, 16, n_tile, true, false, fp16_smem, pipe_opt);
            launch_rocm(kernel_i8, true, smem_i8, i8_min, count_hi, -1);
            launch_rocm(kernel_fp16, true, fp16_smem, count_lo, i8_min - 1, -1);
        }
    }
    else
    {
        const RTCKernel* kernel = get_moe_kernel_rtc(
            device, K2_gate, K2_up, K2_down, cb, 16, n_tile, pipe, false, fp16_smem, pipe_opt);
        launch_rocm(kernel, pipe, fp16_smem, count_lo, count_hi, num_active);
    }
#else
    int effective_mtile = 16;
    int effective_ntile = n_tile;
    if (m_tile > 16)
    {
        TORCH_CHECK(max_tokens_per_expert >= (size_t) m_tile,
                    "exl3_moe: temp buffers hold fewer rows than the tile");
        effective_mtile = m_tile >= 64 ? 64 : 32;
        effective_ntile = 128;
    }

    const RTCKernel* kernel = get_moe_kernel_rtc(
        device, K2_gate, K2_up, K2_down, cb, effective_mtile, effective_ntile, false, false, smem_max);

    TORCH_CHECK(concurrency * MOE_SMS_PER_EXPERT <= (size_t) num_sms, "Concurrency too high for device num_sms");
    int num_groups = MIN((int) concurrency, MOE_MAX_GROUPS);
    int group_size = MOE_SMS_PER_EXPERT;
    if (num_active > 0)
    {
        num_groups = MIN(num_groups, num_active);
        group_size = MIN(num_sms / num_groups, MOE_MAX_SMS_PER_EXPERT);
    }

    int c_lo = count_lo;
    int c_hi = count_hi;

    void* kernelArgs[] =
    {
        &_hidden_state,
        &_temp_state_g,
        &_temp_state_u,
        &_temp_intermediate_g,
        &_temp_intermediate_u,
        &_output_state,
        &_gate_ptrs_trellis,
        &_gate_ptrs_suh,
        &_gate_ptrs_svh,
        &_up_ptrs_trellis,
        &_up_ptrs_suh,
        &_up_ptrs_svh,
        &_down_ptrs_trellis,
        &_down_ptrs_suh,
        &_down_ptrs_svh,
        &_expert_count,
        &_token_sorted,
        &_weight_sorted,
        (void*) &hidden_dim_i,
        (void*) &intermediate_dim_i,
        (void*) &num_experts_i,
        (void*) &num_experts_per_tok_i,
        (void*) &max_tokens_per_expert_i,
        (void*) &num_groups,
        (void*) &act_limit,
        (void*) &act_limit2,
        (void*) &act_function,
        (void*) &K2_gate,
        (void*) &K2_up,
        (void*) &K2_down,
        (void*) &locks,
        &_output_scratch,
        &_fused_base,
        (void*) &c_lo,
        (void*) &c_hi,
        &_order,
        (void*) &num_order
    };

    kernel->set_max_dynamic_smem((size_t) smem_max);
    kernel->launch(group_size, 1, num_groups, kernelArgs, stream, smem_max);
#endif
}

void exl3_moe_gather
(
    at::Tensor output_state,
    const at::Tensor& output_scratch,
    const at::Tensor& flat_expert,
    const at::Tensor& inv_order,
    const at::Tensor& expert_start,
    const at::Tensor& slot_base,
    const at::Tensor& slot_kind,
    const at::Tensor& weight_sorted
)
{
    const Exl3DeviceGuard device_guard(output_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(output_state, kFloat);
    TORCH_CHECK_DTYPE(output_scratch, kFloat);
    TORCH_CHECK_DTYPE(flat_expert, kLong);
    TORCH_CHECK_DTYPE(inv_order, kLong);
    TORCH_CHECK_DTYPE(expert_start, kLong);
    TORCH_CHECK_DTYPE(slot_base, kLong);
    TORCH_CHECK_DTYPE(slot_kind, kLong);
    TORCH_CHECK_DTYPE(weight_sorted, kHalf);
    TORCH_CHECK(output_state.is_contiguous() && output_state.dim() == 2, "exl3_moe_gather: output_state");
    TORCH_CHECK(output_scratch.is_contiguous() && output_scratch.dim() == 2 && output_scratch.size(1) == output_state.size(1),
                "exl3_moe_gather: output_scratch must be [slots, hidden]");
    TORCH_CHECK(flat_expert.is_contiguous() && inv_order.is_contiguous() && expert_start.is_contiguous() &&
                slot_base.is_contiguous() && slot_kind.is_contiguous() && weight_sorted.is_contiguous(),
                "exl3_moe_gather: index tensors must be contiguous");

    int tokens = (int) output_state.size(0);
    if (!tokens) return;
    int hidden_dim = (int) output_state.size(1);
    int num_assign = (int) flat_expert.size(0);
    TORCH_CHECK(num_assign % tokens == 0, "exl3_moe_gather: assignments / tokens");
    int topk = num_assign / tokens;
    int num_experts = (int) slot_kind.size(0);
    TORCH_CHECK(slot_base.size(0) >= num_experts && expert_start.size(0) >= num_experts, "exl3_moe_gather: table sizes");
    TORCH_CHECK(topk <= MOE_GATHER_MAX_TOPK, "exl3_moe_gather: top-k too large");

    const bool vec = (hidden_dim % 4 == 0)
        && ((uintptr_t) output_state.data_ptr() % 16 == 0)
        && ((uintptr_t) output_scratch.data_ptr() % 16 == 0);

    int raw_threads = vec ? MAX(MIN(hidden_dim / 4, 512), MAX(32, topk))
                          : MAX(MIN(hidden_dim, 512), MAX(32, topk));
    int threads = 64;
    if (raw_threads > 256)      threads = 512;
    else if (raw_threads > 128) threads = 256;
    else if (raw_threads > 64)  threads = 128;

    int device = output_state.get_device();
    const RTCKernel* k = get_moe_gather_kernel_rtc(device, vec, threads);

    void* p_out = output_state.data_ptr();
    void* p_scr = output_scratch.data_ptr();
    void* p_fe  = flat_expert.data_ptr();
    void* p_inv = inv_order.data_ptr();
    void* p_es  = expert_start.data_ptr();
    void* p_sb  = slot_base.data_ptr();
    void* p_sk  = slot_kind.data_ptr();
    void* p_ws  = weight_sorted.data_ptr();

    void* args[] = {
        &p_out, &p_scr, &p_fe, &p_inv, &p_es, &p_sb, &p_sk, &p_ws,
        (void*) &hidden_dim, (void*) &topk, (void*) &num_experts
    };
    k->launch(tokens, 1, 1, args, stream, 0);
}

void exl3_moe_rows
(
    const at::Tensor& x,
    const at::Tensor& token_sorted,
    const at::Tensor& seg_start,
    const at::Tensor& seg_count,
    at::Tensor out,
    int64_t cmax
)
{
    const Exl3DeviceGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(out, kHalf);
    TORCH_CHECK_DTYPE(token_sorted, kLong);
    TORCH_CHECK_DTYPE(seg_start, kLong);
    TORCH_CHECK_DTYPE(seg_count, kLong);
    TORCH_CHECK(x.is_contiguous() && x.dim() == 2 && out.is_contiguous() && out.dim() == 2 && out.size(1) == x.size(1),
                "exl3_moe_rows: x [tokens, dim], out [rows, dim]");
    TORCH_CHECK(token_sorted.is_contiguous() && seg_start.is_contiguous() && seg_count.is_contiguous() &&
                seg_start.dim() == 1 && seg_count.dim() == 1 && seg_start.size(0) == seg_count.size(0),
                "exl3_moe_rows: index tensors must be contiguous, one start and count per segment");
    TORCH_CHECK(cmax >= 0, "exl3_moe_rows: negative cmax");

    int64_t rows = out.size(0);
    int dim = (int) x.size(1);
    int segs = (int) seg_start.size(0);
    if (!rows || !dim) return;
    TORCH_CHECK(segs > 0, "exl3_moe_rows: no segments");

    const bool vec = (dim % 8 == 0)
        && ((uintptr_t) x.data_ptr() % 16 == 0)
        && ((uintptr_t) out.data_ptr() % 16 == 0);

    int device = x.get_device();
    void* p_x   = x.data_ptr();
    void* p_ts  = token_sorted.data_ptr();
    void* p_ss  = seg_start.data_ptr();
    void* p_sc  = seg_count.data_ptr();
    void* p_out = out.data_ptr();

    if (cmax > 0)
    {
        TORCH_CHECK(rows == (int64_t) segs * cmax, "exl3_moe_rows: padded out must have segs * cmax rows");
        int cmax_i = (int) cmax;
        const RTCKernel* k = get_moe_rows_kernel_rtc(device, true, vec);
        void* args[] = { &p_x, &p_ts, &p_ss, &p_sc, &p_out, (void*) &cmax_i, (void*) &dim };
        k->launch((int) rows, 1, 1, args, stream, 0);
    }
    else
    {
        const RTCKernel* k = get_moe_rows_kernel_rtc(device, false, vec);
        void* args[] = { &p_x, &p_ts, &p_ss, &p_sc, &p_out, (void*) &segs, (void*) &dim };
        k->launch((int) rows, 1, 1, args, stream, 0);
    }
}
