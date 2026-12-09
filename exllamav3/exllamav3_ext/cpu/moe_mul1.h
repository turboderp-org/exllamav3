#pragma once

#include <ATen/Tensor.h>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

// CPU-side MoE expert GEMM for mul1 (cb2) EXL3 tensors, standalone from the module code so it
// can be benchmarked and driven directly. A layer is registered once (raw pointers into CPU
// trellis/suh/svh tensors, which the caller must keep alive) and then invoked per forward with
// the routing results. Kernels dispatch at runtime on scalar / AVX2 / AVX-512BW / AVX-512+VNNI;
// the mul1 codebook is affine in a byte-sum, so dequantization and the activation product
// fuse into integer dot products (see exl3_moe_cpu_forward for the math).
//
// Current limits: mul1 codebook only, K in [1, 8] or a half-integer rate 1.5 / 2.5 / 3.5. Gated experts with silu/gelu/swiglu_oai
// (act_limit), swiglu_softcap (act_limit, act_limit2) or gateless with relu2; optional per-expert biases (uniform per projection).

struct MoeCpuMatrix
{
    const uint16_t* trellis;
    const at::Half* suh;
    const at::Half* svh;
    const at::Half* bias;   // nullable; added after the output transform
    int k;
    int n;
    int bits;               // bits per weight, integer part
    int hb = 0;             // half-integer rate: bits + 0.5
    // Packed trellis layout on tiers/rates that band it; the loader repacks
    // with the group exl3_moe_cpu_swizzle_group returns, so swz is re-derived from the rate,
    // never trusted from the caller. Tile (kt, nt) stored at (nt/g) * tiles_k * g + kt * g +
    // nt % g, so each banded kernel's tile group reads as one sequential k-stream; on the
    // AVX2 tier (g = 2) integer dwords are planar-repacked (dword w at
    // 8 * (w % bits) + w / bits), or fractional chronological halfword j from native[j ^ 1]
    // is stored at 8 * (j % Q) + j / Q, Q = 2 * bits + 1. Both are part of the g = 2 contract.
    int swz = 0;
};

struct ColdProjSrc
{
    int fd = -1;
    int64_t offset = 0;
    size_t bytes = 0;
};

struct ColdExpertEntry
{
    bool active = false;
    bool gated = false;
    ColdProjSrc g;
    ColdProjSrc u;
    ColdProjSrc d;
};

struct ColdSlot
{
    int expert_id = -1;
    int pin_count = 0;
    uint64_t lru_tick = 0;
    std::vector<uint8_t> buf;
    size_t off_g = 0;
    size_t off_u = 0;
    size_t off_d = 0;
};

struct ColdPool
{
    std::mutex mu;
    std::condition_variable cv;
    int num_slots = 16;
    uint64_t tick = 0;
    bool dontneed = true;
    std::vector<ColdExpertEntry> entries;
    std::vector<ColdSlot> slots;
};

struct MoeCpuLayer
{
    std::vector<MoeCpuMatrix> gates;
    std::vector<MoeCpuMatrix> ups;
    std::vector<MoeCpuMatrix> downs;
    // Tensor references keeping the CPU weight storage alive
    std::vector<at::Tensor> refs;
    int num_experts;
    int hidden_size;      // k of gate/up, n of down (unpadded handling is the caller's problem)
    int interm_size;      // n of gate/up, k of down
    int activation;       // 0 = silu, 1 = gelu, 2 = relu2 (gateless), 3 = swiglu_oai, 5 = swiglu_softcap
    float act_limit;      // silu/gelu/swiglu_oai clamp; swiglu_softcap: cap of the gate's linear factor
    float act_limit2;     // swiglu_softcap: cap of the up projection
    std::vector<uint8_t> is_cold;
    std::unique_ptr<ColdPool> cold;
};

// Register a layer: per-expert tensor lists (CPU, contiguous). Returns a handle.
int64_t exl3_moe_cpu_make_layer
(
    const std::vector<at::Tensor>& gate_trellis,
    const std::vector<at::Tensor>& gate_suh,
    const std::vector<at::Tensor>& gate_svh,
    const std::vector<at::Tensor>& up_trellis,
    const std::vector<at::Tensor>& up_suh,
    const std::vector<at::Tensor>& up_svh,
    const std::vector<at::Tensor>& down_trellis,
    const std::vector<at::Tensor>& down_suh,
    const std::vector<at::Tensor>& down_svh,
    const std::vector<at::Tensor>& gate_bias,
    const std::vector<at::Tensor>& up_bias,
    const std::vector<at::Tensor>& down_bias,
    int64_t activation,
    double act_limit,
    double act_limit2,
    int64_t swizzled        // caller repacked each trellis tensor with exl3_moe_cpu_swizzle_group
);

void exl3_moe_cpu_free_layer(int64_t handle);

// Repack a native [k/16, n/16, ps] uint16 trellis into `dst` using the C++ equivalent of _copy_repacked.
void exl3_moe_cpu_repack_trellis
(
    at::Tensor& dst,
    const at::Tensor& src,
    int64_t group,
    int64_t planar
);

// Attach or update disk-backed cold experts (bounded CPU RAM tail or lent GPU slots) on an existing layer.
// When an expert_id >= layer->num_experts, the layer vectors expand dynamically using supplied aux tensors.
void exl3_moe_cpu_attach_cold
(
    int64_t handle,
    const std::vector<int64_t>& expert_ids,
    const std::vector<std::string>& gate_paths,
    const std::vector<int64_t>& gate_offs,
    const std::vector<int64_t>& gate_bytes,
    const std::vector<std::string>& up_paths,
    const std::vector<int64_t>& up_offs,
    const std::vector<int64_t>& up_bytes,
    const std::vector<std::string>& down_paths,
    const std::vector<int64_t>& down_offs,
    const std::vector<int64_t>& down_bytes,
    const std::vector<at::Tensor>& gate_suh,
    const std::vector<at::Tensor>& gate_svh,
    const std::vector<at::Tensor>& gate_bias,
    const std::vector<at::Tensor>& up_suh,
    const std::vector<at::Tensor>& up_svh,
    const std::vector<at::Tensor>& up_bias,
    const std::vector<at::Tensor>& down_suh,
    const std::vector<at::Tensor>& down_svh,
    const std::vector<at::Tensor>& down_bias,
    int64_t cold_slots
);

// Clear cold-expert active status (e.g. after reclaiming lent GPU slots) and evict matching cache slots.
void exl3_moe_cpu_deactivate_cold(int64_t handle, const std::vector<int64_t>& expert_ids);
// Close cached read-only file descriptors held for cold-disk experts.
void exl3_moe_cpu_close_cold_fds();

// Run the routed experts for one forward:
//   x:        [m, hidden] fp16, CPU
//   selected: [m, top_k] int64, CPU (global expert ids)
//   weights:  [m, top_k] fp16, CPU
//   out:      [m, hidden] fp32, CPU (overwritten)
// Tokens are grouped by expert; each expert runs gate/up GEMVs (int8-VNNI fused mul1 decode),
// the activation, and the down GEMV, accumulating routing-weighted rows into out. Threaded over
// a persistent spin-parked pool; the caller should release the GIL around this.
void exl3_moe_cpu_forward
(
    int64_t handle,
    const at::Tensor& x,
    const at::Tensor& selected,
    const at::Tensor& weights,
    at::Tensor& out,
    int64_t num_threads
);

// Raw-pointer variant used by the persistent worker (moe_handoff.cu): same computation as
// exl3_moe_cpu_forward, expert selection as int32, buffers caller-owned
void exl3_moe_cpu_forward_raw
(
    int64_t handle,
    const at::Half* x,
    const int32_t* sel,
    const at::Half* w,
    float* out,
    int rows,
    int topk,
    int threads
);

// Copy `count` experts' packed trellis tensors (gate, up, down order; gate absent when
// gateless) of a registered layer into a staging buffer, expert-major, parallelized over the
// worker pool. Offsets are deterministic from the layer's matrix dims so the parent can compute
// the same layout for the VRAM-side views.
void exl3_moe_cpu_stage_experts
(
    int64_t handle,
    const uint32_t* expert_ids,
    int count,
    uint8_t* dst,
    int threads
);

// Per-phase profiling of the compute pool, reported to stdout every 512 jobs. Set once at
// worker startup from MoeCpuTuning.cpu_prof (EXL3_MOE_CPU_PROF env).
void exl3_moe_cpu_set_prof(bool enabled);
// Wake helpers before the GPU payload arrives; no work or completion barrier.
void exl3_moe_cpu_pool_prime(int threads);
// Pool threads pin from the first SMT sibling on (a draft component's worker beside the main model's)
void exl3_moe_cpu_pool_pin_siblings();
int64_t exl3_moe_cpu_pool_stress(int threads, int iters, int small, int spin);   // test hook
// Pool topology for host placement: physical-core-first encoded LP order and the physical core
// count; empty when EXL3_MOE_CPU_PIN=0.
std::pair<std::vector<int64_t>, int64_t> exl3_moe_cpu_core_order();

// Kernel availability (dispatch happens internally; these reflect the active tier, post-env-cap).
bool exl3_moe_cpu_has_avx2();
bool exl3_moe_cpu_has_avx512_bw();
bool exl3_moe_cpu_has_avx512_vnni();
bool exl3_moe_cpu_has_avx512_vbmi();

// Smart tier discovery, selection, and auto-benchmarking.
// Canonical tier names: "scalar", "avx2", "bw", "vnni", "vbmi".
std::string exl3_moe_cpu_active_tier();
std::string exl3_moe_cpu_active_tier_display();
std::vector<std::string> exl3_moe_cpu_supported_tiers();
// Select active tier by name (or "heuristic" for the highest supported tier).
// Allowed only when no CPU MoE layers are currently registered (packed layouts depend on tier).
void exl3_moe_cpu_select_tier(const std::string& tier);
// Sub-1s mini-benchmark of all supported SIMD tiers using each tier's packed layout and the real
// worker pool. Returns (best_tier, [(tier, gbps), ...]) sorted fastest-first. If select_best is
// true, activates best_tier before returning.
std::pair<std::string, std::vector<std::pair<std::string, double>>> exl3_moe_cpu_benchmark_tiers(
    int64_t threads,
    int64_t k = 2048,
    int64_t n = 1024,
    double K = 4.0,
    bool swizzled = true,
    bool select_best = true
);

// Packed-layout rules for one trellis rate K (possibly half-integer) under the runtime ISA
// tier. swizzle_group: 0 = native tile order, 8 = band-8 (AVX-512 banded kernels, K8 excepted),
// 2 = band-2 + planar dwords (AVX2 integers) or chronological halfwords (opt-in AVX2
// fractions). planar_layout: 1 = the intra-tile repack paired with group 2.
//
// Single source of truth: the child loader repacks each tensor with these values, the kernels
// dispatch on them, and the GPU streaming path restores the same bytes to native order.
// Query these instead of duplicating the gate. EXL3_MOE_CPU_SWIZZLE=0 makes the loader
// keep native bytes; EXL3_MOE_CPU_FRACTIONAL_SWIZZLE=1 opts AVX2 fractions into packing.
// Set layout policy before process startup; changing it requires fresh parent/worker processes.
int exl3_moe_cpu_swizzle_group(double K);
int exl3_moe_cpu_planar_layout(double K);
