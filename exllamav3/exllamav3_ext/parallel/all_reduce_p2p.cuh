#pragma once

#include <ATen/Tensor.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

// Direct NVLink / CUDA IPC P2P all-reduce ring geometry (per rank in local VRAM).
// Each rank allocates:
//   - Inbox slots: world_size * P2P_REDUCE_SLOTS * P2P_REDUCE_SLOT_BYTES
//   - Per-(src_rank, slot, block) stage flags at offset p2p_sig_offset(world_size)
//   - Per-rank 64-byte P2P write-canary slots at offset p2p_canary_offset(world_size)
//
// Having per-slot signal flags across 8 ring slots guarantees that even when a peer races 1 stage
// ahead (the maximum possible before blocking on our next push), it writes into a disjoint slot
// and disjoint signal word — preventing both ring overwrites and stale contributor-bit reads.
#define P2P_REDUCE_SLOTS 8
#define P2P_REDUCE_SLOT_BYTES (512 * 1024)
#define P2P_MAX_BLOCKS 16
#define P2P_MAX_RANKS 4
#define P2P_SIG_STRIDE (64 / sizeof(uint32_t))
#define P2P_STAGE_WRAP 0x7ffffff8u  // Largest multiple of P2P_REDUCE_SLOTS below 2^31

inline size_t p2p_sig_offset(int world_size)
{
    return (size_t)world_size * P2P_REDUCE_SLOTS * P2P_REDUCE_SLOT_BYTES;
}

inline size_t p2p_canary_offset(int world_size)
{
    return p2p_sig_offset(world_size)
         + (size_t)world_size * P2P_REDUCE_SLOTS * P2P_MAX_BLOCKS * P2P_SIG_STRIDE * sizeof(uint32_t);
}

inline size_t p2p_arena_bytes(int world_size)
{
    return p2p_canary_offset(world_size) + (size_t)P2P_MAX_RANKS * 64;
}

bool cuda_p2p_can_access(int device, int peer);
bool cuda_p2p_enable_access(int device, int peer);
std::tuple<uintptr_t, std::string> cuda_p2p_alloc_and_export(int device, size_t nbytes);
uintptr_t cuda_p2p_open_handle(int device, const std::string& handle_bytes);
void cuda_p2p_close_handle(int device, uintptr_t ptr);
void cuda_p2p_free(int device, uintptr_t ptr);
bool cuda_p2p_push_canary(
    int device,
    int world_size,
    int rank,
    const std::vector<uintptr_t>& peer_ptrs,
    size_t canary_offset
);
bool cuda_p2p_verify_canaries(
    int device,
    int world_size,
    uintptr_t local_ptr,
    size_t canary_offset
);

// Direct NVLink / CUDA IPC P2P all-reduce. Handles both single-shot decode/spec-verify payloads
// (<= P2P_REDUCE_SLOT_BYTES) and arbitrary larger prefill tensors via tiled 512 KB ring chunks.
// Takes 4 raw peer pointers directly (zero pybind11 vector allocation per call).
// Returns the updated stage counter.
uint32_t pg_all_reduce_p2p(
    uintptr_t ctx,
    uintptr_t ctx_dev,
    int world_size,
    int rank,
    int this_device,
    at::Tensor& tensor,
    bool contributor,
    uintptr_t p0,
    uintptr_t p1,
    uintptr_t p2,
    uintptr_t p3,
    uint32_t stage,
    at::Tensor& abort_flag
);

// Multi-block fused NVLink / CUDA IPC P2P All-Reduce + Residual Add + RMSNorm (pre-norm models).
// Computes: residual_x += AllReduce(partial_y); y_norm = RMSNorm(residual_x, norm_w).
// Returns the updated stage counter.
uint32_t pg_all_reduce_p2p_resid_rmsnorm(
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
    uintptr_t p0,
    uintptr_t p1,
    uintptr_t p2,
    uintptr_t p3,
    uint32_t stage,
    at::Tensor& abort_flag
);

// Multi-block fused NVLink / CUDA IPC P2P All-Reduce + Post-RMSNorm + Residual Add + optional Next Pre-RMSNorm
// (sandwich-norm models: Muse-Glimmer, Gemma 2/3/4).
// Computes:
//   y_red = AllReduce(partial_y)
//   residual_x += RMSNorm(y_red, post_w, post_eps, post_bias, post_scale)
//   if y_next is provided:
//     y_next = RMSNorm(residual_x, pre_w, pre_eps, pre_bias, pre_scale)
// Returns the updated stage counter.
uint32_t pg_all_reduce_p2p_post_rmsnorm(
    uintptr_t ctx,
    uintptr_t ctx_dev,
    int world_size,
    int rank,
    int this_device,
    const at::Tensor& partial_y,
    at::Tensor& residual_x,
    const c10::optional<at::Tensor>& post_w,
    float post_eps,
    float post_bias,
    float post_scale,
    const c10::optional<at::Tensor>& pre_w,
    const c10::optional<at::Tensor>& y_next,
    float pre_eps,
    float pre_bias,
    float pre_scale,
    bool contributor,
    uintptr_t p0,
    uintptr_t p1,
    uintptr_t p2,
    uintptr_t p3,
    uint32_t stage,
    at::Tensor& abort_flag
);
