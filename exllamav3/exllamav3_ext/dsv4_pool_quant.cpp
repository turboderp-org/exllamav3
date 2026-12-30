// Pure-C++ host launcher for DeepSeek-V4 quantized DSA pool scatter.
// Device kernel is runtime-compiled via NVRTC / hipRTC from rtc_kernels/q_cache.cuh.

#include "dsv4_pool_quant.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdio>
#include <memory>
#include <string>

#include "util.h"
#include "rtc_kernel.h"
#include "graph.cuh"

namespace {

std::shared_ptr<RTCKernel> get_dsv4_pool_quant_rtc(int dev, int bits, int warps)
{
    char key[64];
    snprintf(key, sizeof(key), "dsv4_pq_b%d_w%d", bits, warps);
    return rtc_get_or_compile(
        dev,
        key,
        {"rtc_kernels/q_cache.cuh"},
        "dsv4_pool_quant_scatter_rtc",
        {
            {"KERNEL_KIND", "4"},
            {"K_BITS",      std::to_string(bits)},
            {"K_WARPS",     std::to_string(warps)},
        },
        {},
        warps * 32, 1, 1,
        0
    );
}

}  // namespace

void dsv4_pool_quant_scatter_gr
(
    const at::Tensor& stage,
    at::Tensor& pool_q,
    at::Tensor& pool_s,
    at::Tensor& pool_r,
    const at::Tensor& pool_bt,
    int position,
    const c10::optional<at::Tensor>& position_tensor,
    int m,
    int seq,
    int pool_epp,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(stage.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(stage, kHalf);
    TORCH_CHECK_DTYPE(pool_q, kInt);
    TORCH_CHECK_DTYPE(pool_s, kHalf);
    TORCH_CHECK_DTYPE(pool_r, kHalf);
    TORCH_CHECK_DTYPE(pool_bt, kInt);
    TORCH_CHECK(stage.is_contiguous() && pool_q.is_contiguous() && pool_s.is_contiguous() &&
                pool_r.is_contiguous() && pool_bt.is_contiguous(), "dsv4_pool_quant_scatter: non-contiguous");

    int hd = (int) stage.size(-1);
    int D_r = (int) pool_r.size(-1);
    int D_c = hd - D_r;
    int G = (int) pool_s.size(-1);
    TORCH_CHECK(D_c == 32 * G && D_c > 0, "dsv4_pool_quant_scatter: D_c must be a positive multiple of 32");
    int bits = (int) pool_q.size(-1) / G;
    TORCH_CHECK(2 <= bits && bits <= 8 && (int) pool_q.size(-1) == G * bits, "dsv4_pool_quant_scatter: bad packed width");
    TORCH_CHECK(pool_epp > 0 && m > 0, "dsv4_pool_quant_scatter: bad epp / m");

    int batch = stage.dim() == 3 ? (int) stage.size(0) : 1;
    int nw_max = (int) stage.size(-2);
    int stage_stride = batch > 1 ? (int) (nw_max * hd) : 0;
    TORCH_CHECK(pool_bt.dim() == 2 && (int) pool_bt.size(0) >= batch, "dsv4_pool_quant_scatter: block table rows < jobs");
    int bt_stride = batch > 1 ? (int) pool_bt.size(1) : 0;

    const void* pos_ptr = nullptr;
    if (position_tensor)
    {
        TORCH_CHECK_DTYPE(position_tensor.value(), kInt);
        pos_ptr = position_tensor.value().data_ptr();
    }
    if (!batch || !seq) return;
    TORCH_CHECK(pool_bt.size(1) > 0, "dsv4_pool_quant_scatter: rows to scatter but no pages in block table");
    int nw = (position + seq) / m - position / m;
    int grid_w = pos_ptr ? seq / m + 1 : nw;
    TORCH_CHECK(grid_w <= nw_max, "dsv4_pool_quant_scatter: staging too small for this step");
    if (grid_w <= 0) return;

    int warps = CEIL_DIVIDE(G, 4);
    TORCH_CHECK(warps >= 1 && warps <= 32, "dsv4_pool_quant_scatter: unsupported warp count ", warps);
    auto k = get_dsv4_pool_quant_rtc(stage.get_device(), bits, warps);

    const void* stage_p = stage.data_ptr();
    void* pq_p = pool_q.data_ptr();
    void* ps_p = pool_s.data_ptr();
    void* pr_p = pool_r.data_ptr();
    const void* bt_p = pool_bt.data_ptr();
    void* args[] =
    {
        &stage_p, &pq_p, &ps_p, &pr_p, &bt_p,
        &bt_stride, &pool_epp, &pos_ptr, &position,
        &m, &seq, &hd, &D_c, &stage_stride
    };
    k->launch(grid_w, batch, 1, args, stream);
}

void dsv4_pool_quant_scatter
(
    const at::Tensor& stage,
    at::Tensor pool_q,
    at::Tensor pool_s,
    at::Tensor pool_r,
    const at::Tensor& pool_bt,
    int position,
    const c10::optional<at::Tensor>& position_tensor,
    int m,
    int seq,
    int pool_epp
)
{
    dsv4_pool_quant_scatter_gr(stage, pool_q, pool_s, pool_r, pool_bt, position, position_tensor,
                               m, seq, pool_epp, nullptr);
}
