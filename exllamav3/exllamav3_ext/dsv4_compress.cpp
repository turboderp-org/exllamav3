// Pure-C++ host launcher for DeepSeek-V4 compressor & SWA ring append.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/dsv4_compress.cuh.

#include "dsv4_compress.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <cstdio>
#include <string>

#include "util.h"
#include "graph.cuh"
#include "rtc_kernel.h"

namespace {

constexpr int DSV4_NUM_THREADS_STORE = 256;

}  // namespace

void dsv4_ring_append_gr
(
    const at::Tensor& kv,
    at::Tensor& ring,
    const at::Tensor& pos,
    const at::Tensor& ring_beg,
    Graph* graph,
    const c10::optional<at::Tensor>& slot_ids
)
{
    const at::cuda::OptionalCUDAGuard device_guard(kv.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(kv, kHalf);
    TORCH_CHECK_DTYPE(ring, kHalf);
    TORCH_CHECK_DTYPE(pos, kInt);
    TORCH_CHECK_DTYPE(ring_beg, kInt);
    TORCH_CHECK_SHAPES(kv, -1, ring, -1, 1);
    int seq = (int) kv.size(0);
    int D = (int) kv.size(-1);
    const void* slot_ids_ptr = nullptr;
    int batch = 1, ring_stride = 0, ring_rows = (int) ring.size(0);
    if (slot_ids)
    {
        TORCH_CHECK_DTYPE(slot_ids.value(), kInt);
        slot_ids_ptr = slot_ids.value().data_ptr();
        batch = (int) slot_ids.value().size(0);
        if (!batch) return;
        seq /= batch;
        ring_rows = (int) ring.size(1);
        ring_stride = ring_rows * D;
    }
    size_t total = (size_t) seq * (size_t) D;
    if (!total) return;

    auto kern = rtc_get_or_compile(
        kv.get_device(),
        "dsv4_ring_append",
        {"rtc_kernels/dsv4_compress.cuh"},
        "dsv4_ring_append_rtc",
        {{"KERNEL_KIND", "2"}},
        {},
        DSV4_NUM_THREADS_STORE, 1, 1,
        0
    );

    const void* kv_ptr = kv.data_ptr();
    void* ring_ptr = ring.data_ptr();
    const void* pos_ptr = pos.data_ptr();
    const void* ring_beg_ptr = ring_beg.data_ptr();

    void* args[] =
    {
        &kv_ptr, &ring_ptr, &pos_ptr, &ring_beg_ptr,
        &seq, &D, &ring_rows, &slot_ids_ptr, &ring_stride
    };
    kern->launch((int) CEIL_DIVIDE(total, DSV4_NUM_THREADS_STORE), batch, 1, args, stream);
}

void dsv4_ring_append
(
    const at::Tensor& kv,
    at::Tensor ring,
    const at::Tensor& pos,
    const at::Tensor& ring_beg,
    const c10::optional<at::Tensor>& slot_ids
)
{
    dsv4_ring_append_gr(kv, ring, pos, ring_beg, nullptr, slot_ids);
}

void dsv4_compress_gr
(
    const at::Tensor& kv_new,
    const at::Tensor& gate_new,
    at::Tensor& ring_kv,
    at::Tensor& ring_gate,
    c10::optional<at::Tensor>& ovl,
    const at::Tensor& ape,
    const at::Tensor& norm_w,
    float rms_norm_eps,
    const at::Tensor& inv_freq,
    at::Tensor& dest_a,
    c10::optional<at::Tensor>& dest_b,
    int position,
    const c10::optional<at::Tensor>& position_tensor,
    int m,
    Graph* graph,
    const c10::optional<at::Tensor>& slot_ids,
    const c10::optional<at::Tensor>& pool_bt,
    int pool_epp,
    bool stage_rel
)
{
    const at::cuda::OptionalCUDAGuard device_guard(kv_new.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(kv_new, kHalf);
    TORCH_CHECK_DTYPE(gate_new, kHalf);
    TORCH_CHECK_DTYPE(ring_kv, kHalf);
    TORCH_CHECK_DTYPE(ring_gate, kHalf);
    TORCH_CHECK_DTYPE(ape, kFloat);
    TORCH_CHECK_DTYPE(norm_w, kHalf);
    TORCH_CHECK_DTYPE(inv_freq, kFloat);
    TORCH_CHECK_DTYPE(dest_a, kHalf);
    TORCH_CHECK_SHAPES_FULL(kv_new, gate_new);
    TORCH_CHECK_SHAPES_FULL(ring_kv, ring_gate);
    TORCH_CHECK_SHAPES(kv_new, -1, ring_kv, -1, 1);
    TORCH_CHECK_SHAPES(kv_new, -1, ape, -1, 1);

    int seq = (int) kv_new.size(0);
    int W = (int) kv_new.size(-1);
    int buf_rows = slot_ids ? (int) ring_kv.size(1) : (int) ring_kv.size(0);
    int Wa = (int) dest_a.size(-1);
    int hd = Wa + (dest_b ? (int) dest_b.value().size(-1) : 0);
    int rd = (int) inv_freq.size(0) * 2;
    TORCH_CHECK(hd > 0, "dsv4_compress: RMS norm over an empty head dim");
    bool overlap = W == 2 * hd;
    TORCH_CHECK(overlap || W == hd, "dsv4_compress: W must be hd or 2 * hd");
    TORCH_CHECK(norm_w.size(0) == hd, "dsv4_compress: norm weight size mismatch");
    TORCH_CHECK(rd % 2 == 0 && rd <= hd && hd <= 1024, "dsv4_compress: bad dims");
    TORCH_CHECK(!overlap || ovl, "dsv4_compress: overlapping mode requires snapshot ring");
    TORCH_CHECK(m > 0, "dsv4_compress: empty compression window (m must be positive)");
    TORCH_CHECK(buf_rows > 0, "dsv4_compress: empty ring");
    int ovl_depth = ovl ? (int) ovl.value().size(slot_ids ? 1 : 0) : 1;
    TORCH_CHECK(ovl_depth > 0, "dsv4_compress: empty snapshot ring");
    if (ovl)
    {
        TORCH_CHECK_DTYPE(ovl.value(), kFloat);
        int mdim = slot_ids ? 3 : 2;
        TORCH_CHECK(ovl.value().size(mdim) == m && ovl.value().size(mdim + 1) == hd,
                    "dsv4_compress: snapshot ring shape mismatch");
    }

    const void* pos_ptr = nullptr;
    if (position_tensor)
    {
        TORCH_CHECK_DTYPE(position_tensor.value(), kInt);
        pos_ptr = position_tensor.value().data_ptr();
    }

    const void* slot_ids_ptr = nullptr;
    int batch = 1;
    int ring_stride = 0, ovl_stride = 0, da_stride = 0, db_stride = 0;
    if (slot_ids)
    {
        TORCH_CHECK_DTYPE(slot_ids.value(), kInt);
        TORCH_CHECK(pos_ptr, "dsv4_compress: batched mode requires position_tensor");
        slot_ids_ptr = slot_ids.value().data_ptr();
        batch = (int) slot_ids.value().size(0);
        if (!batch) return;
        seq /= batch;
        ring_stride = buf_rows * W;
        TORCH_CHECK(!ovl || ovl.value().size(0) > 0, "dsv4_compress: empty snapshot ring");
        ovl_stride = ovl ? (int) (ovl.value().numel() / ovl.value().size(0)) : 0;
        if (!pool_bt)
        {
            TORCH_CHECK(dest_a.size(0) > 0 && (!dest_b || dest_b.value().size(0) > 0), "dsv4_compress: empty destination");
            da_stride = (int) (dest_a.numel() / dest_a.size(0));
            db_stride = dest_b ? (int) (dest_b.value().numel() / dest_b.value().size(0)) : 0;
        }
    }

    const void* pool_bt_ptr = nullptr;
    int bt_stride = 0;
    if (pool_bt)
    {
        TORCH_CHECK_DTYPE(pool_bt.value(), kInt);
        TORCH_CHECK(pool_epp > 0, "dsv4_compress: paged mode requires pool_epp");
        pool_bt_ptr = pool_bt.value().data_ptr();
        if (slot_ids)
        {
            TORCH_CHECK(pool_bt.value().dim() == 2 && pool_bt.value().size(0) == batch,
                        "dsv4_compress: batched mode requires one block table row per job");
            bt_stride = (int) pool_bt.value().size(1);
        }
    }

    if (!seq) return;
    TORCH_CHECK(!pool_bt || pool_bt.value().numel() > 0, "dsv4_compress: rows to compress but no pages in block table");

    const void* kv_new_ptr = kv_new.data_ptr();
    const void* gate_new_ptr = gate_new.data_ptr();
    void* ring_kv_ptr = ring_kv.data_ptr();
    void* ring_gate_ptr = ring_gate.data_ptr();

    int nw = (position + seq) / m - position / m;
    int grid_w = pos_ptr ? seq / m + 1 : nw;

    if (grid_w > 0)
    {
        int threads = CEIL_DIVIDE(hd, 32) * 32;
        size_t shmem = (size_t) (hd + threads / 32) * sizeof(float);

        char key[64];
        snprintf(key, sizeof(key), "dsv4_compress_win_t%d", threads);
        auto kern_w = rtc_get_or_compile(
            kv_new.get_device(),
            key,
            {"rtc_kernels/dsv4_compress.cuh"},
            "dsv4_compress_windows_rtc",
            {{"KERNEL_KIND", "0"}},
            {},
            threads, 1, 1,
            0
        );
        if (shmem > 49152) kern_w->set_max_dynamic_smem(shmem);

        void* ovl_ptr = OPTPTR(ovl);
        const void* ape_ptr = ape.data_ptr();
        const void* norm_w_ptr = norm_w.data_ptr();
        const void* inv_freq_ptr = inv_freq.data_ptr();
        void* dest_a_ptr = dest_a.data_ptr();
        void* dest_b_ptr = OPTPTR(dest_b);
        int overlap_i = overlap ? 1 : 0;
        int stage_rel_i = stage_rel ? 1 : 0;

        void* args_w[] =
        {
            &kv_new_ptr, &gate_new_ptr, &ring_kv_ptr, &ring_gate_ptr,
            &ovl_ptr, &ape_ptr, &norm_w_ptr, &rms_norm_eps, &inv_freq_ptr,
            &dest_a_ptr, &dest_b_ptr, &pos_ptr, &position,
            &seq, &m, &buf_rows, &ovl_depth, &W, &hd, &rd, &Wa,
            &overlap_i, &slot_ids_ptr, &ring_stride, &ovl_stride, &da_stride, &db_stride,
            &pool_bt_ptr, &bt_stride, &pool_epp, &stage_rel_i
        };
        kern_w->launch(grid_w, batch, 1, args_w, stream, (int) shmem);
    }

    int j0 = seq > buf_rows ? seq - buf_rows : 0;
    size_t total = (size_t) (seq - j0) * (size_t) W;
    if (!total) return;

    auto kern_s = rtc_get_or_compile(
        kv_new.get_device(),
        "dsv4_compress_store",
        {"rtc_kernels/dsv4_compress.cuh"},
        "dsv4_compress_store_rtc",
        {{"KERNEL_KIND", "1"}},
        {},
        DSV4_NUM_THREADS_STORE, 1, 1,
        0
    );

    void* args_s[] =
    {
        &kv_new_ptr, &gate_new_ptr, &ring_kv_ptr, &ring_gate_ptr,
        &pos_ptr, &position, &seq, &buf_rows, &W, &j0,
        &slot_ids_ptr, &ring_stride
    };
    kern_s->launch((int) CEIL_DIVIDE(total, DSV4_NUM_THREADS_STORE), batch, 1, args_s, stream);
}

void dsv4_compress
(
    const at::Tensor& kv_new,
    const at::Tensor& gate_new,
    at::Tensor ring_kv,
    at::Tensor ring_gate,
    c10::optional<at::Tensor> ovl,
    const at::Tensor& ape,
    const at::Tensor& norm_w,
    float rms_norm_eps,
    const at::Tensor& inv_freq,
    at::Tensor dest_a,
    c10::optional<at::Tensor> dest_b,
    int position,
    const c10::optional<at::Tensor>& position_tensor,
    int m,
    const c10::optional<at::Tensor>& slot_ids,
    const c10::optional<at::Tensor>& pool_bt,
    int pool_epp,
    bool stage_rel
)
{
    dsv4_compress_gr
    (
        kv_new,
        gate_new,
        ring_kv,
        ring_gate,
        ovl,
        ape,
        norm_w,
        rms_norm_eps,
        inv_freq,
        dest_a,
        dest_b,
        position,
        position_tensor,
        m,
        nullptr,
        slot_ids,
        pool_bt,
        pool_epp,
        stage_rel
    );
}
