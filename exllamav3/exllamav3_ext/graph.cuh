#pragma once

#include <ATen/Tensor.h>
#include <vector>
#include <cstdint>
#include <pybind11/pybind11.h>
namespace py = pybind11;
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda.h>

using PPTR = std::tuple<int, void*>;

enum GraphedParams
{
    GP_end,

    GP_gemm_A,
    GP_gemm_B_trellis,
    GP_gemm_C,
    GP_gemm_B_suh,
    GP_gemm_A_had,
    GP_gemm_B_svh,

    GP_mgemm,
    GP_mgemm_A,
    GP_mgemm_C,
    GP_mgemm_indices,
    GP_mgemm_weights,

    GP_silu_mul_x,
    GP_silu_mul_y,
    GP_silu_mul_z,

    GP_gelu_mul_x,
    GP_gelu_mul_y,
    GP_gelu_mul_z,

    GP_relu2_mul_x,
    GP_relu2_mul_y,
    GP_relu2_mul_z,

    GP_relu_mul_x,
    GP_relu_mul_y,
    GP_relu_mul_z,

    GP_xielu_x,
    GP_xielu_y,

    GP_add_sigmoid_gate,
    GP_add_sigmoid_gate_x,
    GP_add_sigmoid_gate_y,
    GP_add_sigmoid_gate_z,

    GP_add_sigmoid_gate_proj,
    GP_add_sigmoid_gate_proj_x,
    GP_add_sigmoid_gate_proj_y,
    GP_add_sigmoid_gate_proj_z,

    GP_add_x,
    GP_add_y,
    GP_add_z,

    GP_gdn_ba_x,
    GP_conv1d_state,
    GP_conv1d_slots,
    GP_gdn_rule_state,
    GP_gdn_rule_slots,
    GP_gdn_rule_slots_in,

    GP_rope_inv_freq,
    GP_rope_position,
    GP_rope_positions,
    GP_rope_position_ids,
    GP_rope_pid_stride,

    GP_qcache_seqlens,
    GP_qcache_block_table,
    GP_qcache_blocks_per_seq,

    GP_attn_seqlens,
    GP_attn_block_table,
    GP_attn_num_pages,
    GP_attn_split_len,
    GP_attn_num_splits,

    GP_copy2d_src,
    GP_copy2d_dst,

    GP_dsa_qpos,
    GP_dsa_win_floor,
    GP_dsa_ring_beg,
    GP_dsa_pool_len,
    GP_dsa_T,
    GP_dsa_bound_max,
    GP_dsa_scores,
    GP_dsa_stride,
    GP_dsa_indices,
    GP_dsa_k_len,
    GP_dsa_shared_hw,

    GP_moe_bias_add_sel,
    GP_moe_bias_add_weighted_sel,
    GP_moe_bias_add_weighted_weights,

    GP_lora_x,
    GP_lora_y,

    GP_head_clip_positions,
    GP_row_proj_x
};

class Graph
{
public:
    cudaStream_t capture_stream;
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;

    // (kernel, param_id, param_offset, value size in bytes). Scalar args (4-byte ints) can be
    // patched too: kernelParams[i] points to each argument's own storage, but adjacent args may
    // be packed, so only `size` bytes are written
    std::vector<std::tuple<void*, int, int, int>> graph_sites;
    std::vector<std::tuple<int, int, int, int>> graph_node_sites;

    std::vector<cudaGraphNode_t> nodes;
    std::vector<cudaKernelNodeParams> node_params;
    // Kernel nodes captured from driver-API launches (Triton cubins) cannot be read through the
    // runtime API ("invalid device function"); their params live here instead
    std::vector<CUDA_KERNEL_NODE_PARAMS> node_params_drv;
    std::vector<char> node_is_driver;
    std::vector<void*> current_values;
    std::vector<bool> node_needs_update;

    bool capture_active;
    bool need_cublas;
    bool ready;
    bool ready_to_record;
    bool disabled;

    // Launch-sequence epoch. A captured graph is a fixed node list, so anything that adds or
    // removes nodes from a run_gr() workload after capture (attaching or detaching a runtime
    // LoRA on a BC_LinearEXL3 the graph projects through) has to re-record it. Rather than track
    // which graphs reference which linear, such a change bumps the global epoch; a graph captured
    // under an older epoch is dropped by refresh() on its next run and re-recorded like a fresh
    // one. Changes are rare (adapter load/unload), so invalidating every graph is fine
    static uint64_t structure_epoch;
    uint64_t captured_epoch;
    static void bump_structure_epoch() { ++structure_epoch; }

    Graph();
    ~Graph();

    cudaStream_t capture_begin();
    void capture_end();
    // Best effort, no throwing. Call on the thread/device that began capture.
    void capture_abort() noexcept;
    // Drop a graph captured (or warmed up) before the current structure epoch so the owner
    // re-warms and re-records it. Fast path is a single inline integer compare when no adapter
    // has changed. Returns true when the graph was invalidated
    inline bool refresh()
    {
        if (captured_epoch == structure_epoch) return false;
        return refresh_slow();
    }
    bool refresh_slow();

    void record_param(void* kernel, int param_id, int param_offset, int size = 8);
    void launch(std::vector<PPTR> params, cudaStream_t stream);

    void inspect_graph();
};


// Keep capture lifetime on the same thread/device as the launch sequence.
// All native capture callers use this scope, including failures in run_gr.
class GraphCapture
{
    Graph& owner;
    bool finished = false;
public:
    explicit GraphCapture(Graph& graph) : owner(graph) { owner.capture_begin(); }
    ~GraphCapture() noexcept { if (!finished) owner.capture_abort(); }
    GraphCapture(const GraphCapture&) = delete;
    GraphCapture& operator=(const GraphCapture&) = delete;
    void finish() { owner.capture_end(); finished = true; }
};
