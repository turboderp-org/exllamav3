#pragma once

#include <ATen/Tensor.h>
#include <vector>

void moe_unswizzle_trellis
(
    const at::Tensor& src,      // staged batch (int16 flat), band-swizzled tiles
    const at::Tensor& dst,      // same size, receives native (k/16, n/16, 16K) tile order
    int64_t num_experts,
    int64_t expert_stride_b,    // bytes per expert in the batch
    int64_t proj_off_b,         // byte offset of this projection within an expert
    int64_t tiles_k,
    int64_t tiles_n,
    double K,
    int64_t group = 0,            // packed tile group of these bytes (0/2/8, exl3_moe_cpu_swizzle_group);
                                  // 0: plain copy (e.g. never-swizzled projections)
    int64_t planar = 0            // 1: invert planar dword/halfword order (exl3_moe_cpu_planar_layout)
);

// Multi-NUMA N-split reassembly + unswizzle: `src` holds W worker sub-batches laid out back-to-back
// (worker w at byte offset w_base_b[w], expert stride w_expert_stride_b[w], projection offset
// w_proj_off_b[w]), where each worker holds tiles [w_tile_start[w], w_tile_start[w] + w_tile_count[w])
// along N (split_along_k == false, gate/up) or along K (split_along_k == true, down). Writes native
// (tiles_k, tiles_n, 16K) order into `dst`.
void moe_unswizzle_trellis_nsplit
(
    const at::Tensor& src,
    const at::Tensor& dst,
    int64_t num_experts,
    int64_t dst_expert_stride_b,
    int64_t dst_proj_off_b,
    int64_t tiles_k,
    int64_t tiles_n,
    double K,
    int64_t group,
    int64_t planar,
    bool split_along_k,
    const std::vector<int64_t>& w_base_b,
    const std::vector<int64_t>& w_expert_stride_b,
    const std::vector<int64_t>& w_proj_off_b,
    const std::vector<int64_t>& w_tile_start,
    const std::vector<int64_t>& w_tile_count
);
