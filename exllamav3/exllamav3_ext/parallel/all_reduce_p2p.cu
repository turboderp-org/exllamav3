#include "all_reduce_p2p.cuh"

#if defined(USE_ROCM)

#include <c10/util/Exception.h>

bool cuda_p2p_can_access(int, int) { return false; }
bool cuda_p2p_enable_access(int, int) { return false; }
std::tuple<uintptr_t, std::string> cuda_p2p_alloc_and_export(int, size_t) {
    TORCH_CHECK(false, "cuda_p2p_alloc_and_export: not supported on ROCm");
}
uintptr_t cuda_p2p_open_handle(int, const std::string&) {
    TORCH_CHECK(false, "cuda_p2p_open_handle: not supported on ROCm");
}
void cuda_p2p_close_handle(int, uintptr_t) {}
void cuda_p2p_free(int, uintptr_t) {}
bool cuda_p2p_push_canary(int, int, int, const std::vector<uintptr_t>&, size_t) { return false; }
bool cuda_p2p_verify_canaries(int, int, uintptr_t, size_t) { return false; }
uint32_t pg_all_reduce_p2p(
    uintptr_t, uintptr_t, int, int, int, at::Tensor&, bool,
    uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint32_t, at::Tensor&
) {
    TORCH_CHECK(false, "pg_all_reduce_p2p: not supported on ROCm");
}
uint32_t pg_all_reduce_p2p_resid_rmsnorm(
    uintptr_t, uintptr_t, int, int, int, const at::Tensor&, at::Tensor&,
    const c10::optional<at::Tensor>&, at::Tensor&, float, float, float, bool,
    uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint32_t, at::Tensor&
) {
    TORCH_CHECK(false, "pg_all_reduce_p2p_resid_rmsnorm: not supported on ROCm");
}
uint32_t pg_all_reduce_p2p_post_rmsnorm(
    uintptr_t, uintptr_t, int, int, int, const at::Tensor&, at::Tensor&,
    const c10::optional<at::Tensor>&, float, float, float,
    const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
    float, float, float, bool,
    uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint32_t, at::Tensor&
) {
    TORCH_CHECK(false, "pg_all_reduce_p2p_post_rmsnorm: not supported on ROCm");
}

#else

#include <algorithm>
#include <cstring>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "context.cuh"
#include "timeout.cuh"
#include "wire_pack.cuh"

namespace {

static inline void p2p_consume_error(cudaError_t cr)
{
    if (cr != cudaSuccess) cudaGetLastError();
}

static inline uint32_t p2p_next_stage(uint32_t stage)
{
    uint32_t next = stage + 1u;
    return (next >= P2P_STAGE_WRAP) ? 0u : next;
}

struct P2PPeerPtrs
{
    uint8_t* ptr[P2P_MAX_RANKS];
};

static inline P2PPeerPtrs make_peer_ptrs_raw(
    uintptr_t p0, uintptr_t p1, uintptr_t p2, uintptr_t p3, int world_size, const char* tag
)
{
    P2PPeerPtrs pp {};
    pp.ptr[0] = reinterpret_cast<uint8_t*>(p0);
    pp.ptr[1] = reinterpret_cast<uint8_t*>(p1);
    pp.ptr[2] = reinterpret_cast<uint8_t*>(p2);
    pp.ptr[3] = reinterpret_cast<uint8_t*>(p3);
    for (int r = 0; r < world_size; ++r)
        TORCH_CHECK(pp.ptr[r] != nullptr, tag, ": null peer pointer for rank ", r);
    return pp;
}

static P2PPeerPtrs make_peer_ptrs(const std::vector<uintptr_t>& peer_ptrs, int world_size)
{
    TORCH_CHECK((int)peer_ptrs.size() == world_size, "pg_all_reduce_p2p: peer_ptrs length mismatch");
    P2PPeerPtrs pp {};
    for (int r = 0; r < world_size; ++r)
    {
        TORCH_CHECK(peer_ptrs[r] != 0, "pg_all_reduce_p2p: null peer pointer for rank ", r);
        pp.ptr[r] = reinterpret_cast<uint8_t*>(peer_ptrs[r]);
    }
    return pp;
}

static inline void check_aligned_contig(const at::Tensor& t, const char* tag, const char* name)
{
    TORCH_CHECK(t.is_contiguous(), tag, ": ", name, " must be contiguous");
    TORCH_CHECK((((uintptr_t)t.data_ptr()) & 15u) == 0u, tag, ": ", name, " must be 16-byte aligned");
}

__device__ __forceinline__ void p2p_apply_weight_8f(
    float v[8],
    const uint8_t* __restrict__ w_ptr,
    int j,
    int w_mode,
    float bias,
    float rmf
)
{
    if (w_mode == 1)
    {
        uint4 wv = ((const uint4*) w_ptr)[j];
        half2 w0 = *reinterpret_cast<const half2*>(&wv.x);
        half2 w1 = *reinterpret_cast<const half2*>(&wv.y);
        half2 w2 = *reinterpret_cast<const half2*>(&wv.z);
        half2 w3 = *reinterpret_cast<const half2*>(&wv.w);
        float w[8] = {
            __half2float(w0.x) + bias, __half2float(w0.y) + bias,
            __half2float(w1.x) + bias, __half2float(w1.y) + bias,
            __half2float(w2.x) + bias, __half2float(w2.y) + bias,
            __half2float(w3.x) + bias, __half2float(w3.y) + bias
        };
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = v[k] * w[k] * rmf;
    }
    else if (w_mode == 2)
    {
        uint4 wv = ((const uint4*) w_ptr)[j];
        float w[8] = {
            __uint_as_float(wv.x << 16) + bias,
            __uint_as_float(wv.x & 0xffff0000u) + bias,
            __uint_as_float(wv.y << 16) + bias,
            __uint_as_float(wv.y & 0xffff0000u) + bias,
            __uint_as_float(wv.z << 16) + bias,
            __uint_as_float(wv.z & 0xffff0000u) + bias,
            __uint_as_float(wv.w << 16) + bias,
            __uint_as_float(wv.w & 0xffff0000u) + bias
        };
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = v[k] * w[k] * rmf;
    }
    else
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = v[k] * rmf;
    }
}

__device__ __forceinline__ void p2p_add_resid_8f(
    uint8_t* __restrict__ residual_x,
    size_t row_off,
    int j,
    int res_fp16,
    const float delta[8],
    float xv[8]
)
{
    if (res_fp16)
    {
        uint4 rv = ((const uint4*)((const half*)residual_x + row_off))[j];
        half2 h0 = *reinterpret_cast<const half2*>(&rv.x);
        half2 h1 = *reinterpret_cast<const half2*>(&rv.y);
        half2 h2 = *reinterpret_cast<const half2*>(&rv.z);
        half2 h3 = *reinterpret_cast<const half2*>(&rv.w);
        h0 = __floats2half2_rn(__half2float(h0.x) + delta[0], __half2float(h0.y) + delta[1]);
        h1 = __floats2half2_rn(__half2float(h1.x) + delta[2], __half2float(h1.y) + delta[3]);
        h2 = __floats2half2_rn(__half2float(h2.x) + delta[4], __half2float(h2.y) + delta[5]);
        h3 = __floats2half2_rn(__half2float(h3.x) + delta[6], __half2float(h3.y) + delta[7]);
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
        xv[0] = r0.x + delta[0]; xv[1] = r0.y + delta[1];
        xv[2] = r0.z + delta[2]; xv[3] = r0.w + delta[3];
        xv[4] = r1.x + delta[4]; xv[5] = r1.y + delta[5];
        xv[6] = r1.z + delta[6]; xv[7] = r1.w + delta[7];
        rx4[2 * j]     = float4{xv[0], xv[1], xv[2], xv[3]};
        rx4[2 * j + 1] = float4{xv[4], xv[5], xv[6], xv[7]};
    }
}

__device__ __forceinline__ void p2p_load_resid_8f(
    const uint8_t* __restrict__ residual_x,
    size_t row_off,
    int j,
    int res_fp16,
    float xv[8]
)
{
    if (res_fp16)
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
}

__device__ __forceinline__ void p2p_store_norm_out_8f(
    uint8_t* __restrict__ y_out,
    size_t row_off,
    int j,
    int out_fp32,
    const float xv[8]
)
{
    if (out_fp32)
    {
        float4* yo4 = (float4*)((float*)y_out + row_off);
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
        ((uint4*)((half*)y_out + row_off))[j] = packed;
    }
}

template <int py_dtype, int NRANKS>
__device__ __forceinline__ void p2p_reduce_idx_8f(
    const uint8_t* __restrict__ local_base,
    const uint8_t* __restrict__ partial_y,
    uint32_t slot,
    int rank,
    uint32_t cmask,
    int idx,
    bool has_cached_self,
    uint4 cached_self,
    float acc[8]
)
{
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
    bool first = true;
    #pragma unroll
    for (int r = 0; r < NRANKS; ++r)
    {
        if (!(cmask & (1u << r))) continue;
        uint4 p;
        if (r == rank)
            p = has_cached_self ? cached_self : tp_wire_pack_u4<py_dtype>(partial_y, (size_t)idx);
        else
        {
            const size_t in_off = ((size_t)r * P2P_REDUCE_SLOTS + (size_t)slot) * P2P_REDUCE_SLOT_BYTES;
            const uint4* inbox = (const uint4*)(local_base + in_off);
            p = ldg_cv_u128(inbox + idx);
        }
        float vals[8];
        tp_wire_unpack_8f<py_dtype>(p, vals);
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
}

template <int NUM_WARPS>
__device__ __forceinline__ float p2p_block_sum(float val, int warp_id, int lane_id, float* s_warp_sum)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_xor_sync(0xffffffffu, val, off);
    if (lane_id == 0) s_warp_sum[warp_id] = val;
    __syncthreads();
    float rsum = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w)
        rsum += s_warp_sum[w];
    return rsum;
}

__device__ __forceinline__ size_t p2p_sig_word_index(int src_rank, uint32_t slot, int blk)
{
    return ((((size_t)src_rank * P2P_REDUCE_SLOTS + (size_t)slot) * P2P_MAX_BLOCKS) + (size_t)blk) * P2P_SIG_STRIDE;
}

// Per-(slot, block) 1-shot NVLink/IPC P2P sync:
//   1. Push release-sys stage signal directly into each peer's VRAM signal table for (rank, slot, blk).
//   2. Spin-poll ONLY local VRAM signal table (zero cross-GPU polling traffic).
//   3. Exact target match (target = stage + 1 in [1..P2P_STAGE_WRAP], never 0).
template <int NRANKS>
__device__ __forceinline__ uint32_t p2p_sync_block
(
    PGContext* __restrict__ ctx,
    const P2PPeerPtrs& peers,
    size_t sig_off,
    int rank,
    uint32_t slot,
    int blk,
    uint32_t stage,
    bool contributor,
    uint32_t* abort_flag
)
{
    const uint32_t target = stage + 1u;
    const uint32_t pub = contributor ? target : (target | 0x80000000u);
    const size_t my_pub_idx = p2p_sig_word_index(rank, slot, blk);

    #pragma unroll
    for (int r = 0; r < NRANKS; ++r)
    {
        if (r == rank) continue;
        uint32_t* remote_sig = (uint32_t*)(peers.ptr[r] + sig_off) + my_pub_idx;
        stg_release_sys_u32(remote_sig, pub);
    }

    uint32_t* local_sigs = (uint32_t*)(peers.ptr[rank] + sig_off);
    uint32_t cmask = contributor ? (1u << rank) : 0u;
    #pragma unroll
    for (int r = 0; r < NRANKS; ++r)
    {
        if (r == rank) continue;
        const uint32_t* my_sig = local_sigs + p2p_sig_word_index(r, slot, blk);
        uint32_t spins = 0;
        uint64_t sleep = SYNC_MIN_SLEEP;
        uint64_t deadline = 0;
        uint32_t fv = 0;
        while (true)
        {
            fv = ldg_acquire_sys_u32(my_sig);
            if ((fv & 0x7fffffffu) == target) break;
            if (spins < 512)
            {
                ++spins;
                __nanosleep(32);
            }
            else
            {
                if (!deadline) deadline = sync_deadline();
                __nanosleep(sleep);
                if (sleep < SYNC_MAX_SLEEP) sleep <<= 1;
                else if (check_timeout(ctx, deadline, "pg_all_reduce_p2p"))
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

__global__ void p2p_push_canary_kernel(
    P2PPeerPtrs peers,
    size_t canary_off,
    int world_size,
    int rank
)
{
    const uint32_t val = 0xA55A0000u | (uint32_t)rank;
    for (int dst = 0; dst < world_size; ++dst)
    {
        uint32_t* p = (uint32_t*)(peers.ptr[dst] + canary_off + (size_t)rank * 64);
        stg_release_sys_u32(p, val);
    }
}

__global__ void p2p_verify_canary_kernel(
    const uint8_t* local_ptr,
    size_t canary_off,
    int world_size,
    uint32_t* out_ok
)
{
    uint32_t ok = 1u;
    for (int r = 0; r < world_size; ++r)
    {
        const uint32_t* p = (const uint32_t*)(local_ptr + canary_off + (size_t)r * 64);
        uint32_t got = ldg_acquire_sys_u32(p);
        uint32_t expected = 0xA55A0000u | (uint32_t)r;
        if (got != expected) ok = 0u;
    }
    *out_ok = ok;
}

// ---------------------------------------------------------------------------------------------
// 1. Multi-block 1-shot P2P Push All-Reduce
// ---------------------------------------------------------------------------------------------
template <int dtype, int NRANKS, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS)
void pg_all_reduce_p2p_kernel
(
    PGContext* __restrict__ ctx,
    P2PPeerPtrs peers,
    uint8_t* __restrict__ data_ptr,
    int n8,
    int rank,
    uint32_t stage,
    bool contributor,
    uint32_t* abort_flag
)
{
    const int blk = (int)blockIdx.x;
    const int nblk = (int)gridDim.x;
    const int t = (int)threadIdx.x;
    const uint32_t slot = stage & (P2P_REDUCE_SLOTS - 1u);
    const size_t sig_off = (size_t)NRANKS * P2P_REDUCE_SLOTS * P2P_REDUCE_SLOT_BYTES;
    const size_t remote_inbox_off = ((size_t)rank * P2P_REDUCE_SLOTS + (size_t)slot) * P2P_REDUCE_SLOT_BYTES;

    const int per_blk = (n8 + nblk - 1) / nblk;
    const int b_start = blk * per_blk;
    const int b_end = min(b_start + per_blk, n8);
    const int b_len = max(0, b_end - b_start);

    uint4 cached_pack = {0, 0, 0, 0};
    const bool single_pass = (b_len <= BLOCK_THREADS);
    if (contributor && b_len > 0)
    {
        if (single_pass)
        {
            if (t < b_len)
            {
                int idx = b_start + t;
                cached_pack = tp_wire_pack_u4<dtype>(data_ptr, (size_t)idx);
                #pragma unroll
                for (int r = 0; r < NRANKS; ++r)
                {
                    if (r == rank) continue;
                    ((uint4*)(peers.ptr[r] + remote_inbox_off))[idx] = cached_pack;
                }
            }
        }
        else
        {
            for (int off = t; off < b_len; off += BLOCK_THREADS)
            {
                int idx = b_start + off;
                uint4 pack = tp_wire_pack_u4<dtype>(data_ptr, (size_t)idx);
                #pragma unroll
                for (int r = 0; r < NRANKS; ++r)
                {
                    if (r == rank) continue;
                    ((uint4*)(peers.ptr[r] + remote_inbox_off))[idx] = pack;
                }
            }
        }
    }
    __syncthreads();

    __shared__ uint32_t s_cmask;
    if (t == 0)
        s_cmask = p2p_sync_block<NRANKS>(ctx, peers, sig_off, rank, slot, blk, stage, contributor, abort_flag);
    __syncthreads();
    if (*abort_flag) return;
    const uint32_t cmask = s_cmask;

    uint8_t* local_base = peers.ptr[rank];
    for (int off = t; off < b_len; off += BLOCK_THREADS)
    {
        int idx = b_start + off;
        float acc[8];
        p2p_reduce_idx_8f<dtype, NRANKS>(local_base, data_ptr, slot, rank, cmask, idx, single_pass, cached_pack, acc);
        tp_wire_store_8f<dtype>(data_ptr, (size_t)idx, acc);
    }
}

// ---------------------------------------------------------------------------------------------
// 2. Multi-block Fused P2P All-Reduce + Residual Add + RMSNorm (Pre-Norm blocks)
//    1024-thread fast path keeps every dim <= 8192 row in registers (0 register spills).
// ---------------------------------------------------------------------------------------------
template <int py_dtype, int NRANKS>
__global__ __launch_bounds__(1024)
void pg_all_reduce_p2p_resid_rmsnorm_kernel
(
    PGContext* __restrict__ ctx,
    P2PPeerPtrs peers,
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
    constexpr int BLOCK_THREADS = 1024;
    constexpr int NUM_WARPS = 32;
    const int blk = (int)blockIdx.x;
    const int nblk = (int)gridDim.x;
    const int t = (int)threadIdx.x;
    const int d8 = dim >> 3;
    const uint32_t slot = stage & (P2P_REDUCE_SLOTS - 1u);
    const size_t sig_off = (size_t)NRANKS * P2P_REDUCE_SLOTS * P2P_REDUCE_SLOT_BYTES;
    const size_t remote_inbox_off = ((size_t)rank * P2P_REDUCE_SLOTS + (size_t)slot) * P2P_REDUCE_SLOT_BYTES;

    const bool one_row_blk = (blk + nblk >= rows);
    const bool single_col = (d8 <= BLOCK_THREADS);
    const bool cache_py = one_row_blk && single_col;
    uint4 cached_py = {0, 0, 0, 0};

    if (contributor)
    {
        if (cache_py)
        {
            if (t < d8)
            {
                int idx = blk * d8 + t;
                cached_py = tp_wire_pack_u4<py_dtype>(partial_y, (size_t)idx);
                #pragma unroll
                for (int r = 0; r < NRANKS; ++r)
                {
                    if (r == rank) continue;
                    ((uint4*)(peers.ptr[r] + remote_inbox_off))[idx] = cached_py;
                }
            }
        }
        else
        {
            for (int row = blk; row < rows; row += nblk)
            {
                const int row_base8 = row * d8;
                for (int j = t; j < d8; j += BLOCK_THREADS)
                {
                    int idx = row_base8 + j;
                    uint4 pack = tp_wire_pack_u4<py_dtype>(partial_y, (size_t)idx);
                    #pragma unroll
                    for (int r = 0; r < NRANKS; ++r)
                    {
                        if (r == rank) continue;
                        ((uint4*)(peers.ptr[r] + remote_inbox_off))[idx] = pack;
                    }
                }
            }
        }
    }
    __syncthreads();

    __shared__ uint32_t s_cmask;
    if (t == 0)
        s_cmask = p2p_sync_block<NRANKS>(ctx, peers, sig_off, rank, slot, blk, stage, contributor, abort_flag);
    __syncthreads();
    if (*abort_flag) return;
    const uint32_t cmask = s_cmask;

    const int warp_id = t >> 5;
    const int lane_id = t & 31;
    __shared__ float s_warp_sum[NUM_WARPS];
    uint8_t* local_base = peers.ptr[rank];

    for (int row = blk; row < rows; row += nblk)
    {
        const int row_base8 = row * d8;
        const size_t row_off = (size_t)row * (size_t)dim;

        if (single_col)
        {
            float xv[8];
            float sq = 0.0f;
            if (t < d8)
            {
                float acc[8];
                p2p_reduce_idx_8f<py_dtype, NRANKS>(local_base, partial_y, slot, rank, cmask, row_base8 + t, cache_py, cached_py, acc);
                tp_wire_round_8f<py_dtype>(acc);
                p2p_add_resid_8f(residual_x, row_off, t, res_fp16, acc, xv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) sq = fmaf(xv[k], xv[k], sq);
            }
            float rsum = p2p_block_sum<NUM_WARPS>(sq, warp_id, lane_id, s_warp_sum);
            float rmf = rsqrtf(rsum / (float)dim + eps) * constant_scale;
            if (t < d8)
            {
                p2p_apply_weight_8f(xv, norm_w, t, w_mode, constant_bias, rmf);
                p2p_store_norm_out_8f(y_norm, row_off, t, out_fp32, xv);
            }
        }
        else
        {
            float sq = 0.0f;
            for (int j = t; j < d8; j += BLOCK_THREADS)
            {
                float acc[8], xv[8];
                p2p_reduce_idx_8f<py_dtype, NRANKS>(local_base, partial_y, slot, rank, cmask, row_base8 + j, false, cached_py, acc);
                tp_wire_round_8f<py_dtype>(acc);
                p2p_add_resid_8f(residual_x, row_off, j, res_fp16, acc, xv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) sq = fmaf(xv[k], xv[k], sq);
            }
            float rsum = p2p_block_sum<NUM_WARPS>(sq, warp_id, lane_id, s_warp_sum);
            float rmf = rsqrtf(rsum / (float)dim + eps) * constant_scale;
            for (int j = t; j < d8; j += BLOCK_THREADS)
            {
                float xv[8];
                p2p_load_resid_8f(residual_x, row_off, j, res_fp16, xv);
                p2p_apply_weight_8f(xv, norm_w, j, w_mode, constant_bias, rmf);
                p2p_store_norm_out_8f(y_norm, row_off, j, out_fp32, xv);
            }
        }

        if (row + nblk < rows)
            __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------
// 3. Multi-block Fused P2P All-Reduce + Post-RMSNorm + Residual Add + optional Next Pre-RMSNorm
//    (Sandwich-norm blocks: Muse-Glimmer, Gemma 2/3/4)
//    Fuses AllReduce + post_norm(y, residual=x) + next_pre_norm(x) into one kernel launch.
// ---------------------------------------------------------------------------------------------
template <int py_dtype, int NRANKS>
__global__ __launch_bounds__(1024)
void pg_all_reduce_p2p_post_rmsnorm_kernel
(
    PGContext* __restrict__ ctx,
    P2PPeerPtrs peers,
    const uint8_t* __restrict__ partial_y,
    uint8_t* __restrict__ residual_x,
    const uint8_t* __restrict__ post_w,
    float post_eps,
    float post_bias,
    float post_scale,
    int post_w_mode,
    const uint8_t* __restrict__ pre_w,
    uint8_t* __restrict__ y_next,
    float pre_eps,
    float pre_bias,
    float pre_scale,
    int pre_w_mode,
    int has_next,
    int res_fp16,
    int out_fp32,
    int rows,
    int dim,
    int rank,
    uint32_t stage,
    bool contributor,
    uint32_t* abort_flag
)
{
    constexpr int BLOCK_THREADS = 1024;
    constexpr int NUM_WARPS = 32;
    const int blk = (int)blockIdx.x;
    const int nblk = (int)gridDim.x;
    const int t = (int)threadIdx.x;
    const int d8 = dim >> 3;
    const uint32_t slot = stage & (P2P_REDUCE_SLOTS - 1u);
    const size_t sig_off = (size_t)NRANKS * P2P_REDUCE_SLOTS * P2P_REDUCE_SLOT_BYTES;
    const size_t remote_inbox_off = ((size_t)rank * P2P_REDUCE_SLOTS + (size_t)slot) * P2P_REDUCE_SLOT_BYTES;

    const bool one_row_blk = (blk + nblk >= rows);
    const bool single_col = (d8 <= BLOCK_THREADS);
    const bool cache_py = one_row_blk && single_col;
    uint4 cached_py = {0, 0, 0, 0};

    if (contributor)
    {
        if (cache_py)
        {
            if (t < d8)
            {
                int idx = blk * d8 + t;
                cached_py = tp_wire_pack_u4<py_dtype>(partial_y, (size_t)idx);
                #pragma unroll
                for (int r = 0; r < NRANKS; ++r)
                {
                    if (r == rank) continue;
                    ((uint4*)(peers.ptr[r] + remote_inbox_off))[idx] = cached_py;
                }
            }
        }
        else
        {
            for (int row = blk; row < rows; row += nblk)
            {
                const int row_base8 = row * d8;
                for (int j = t; j < d8; j += BLOCK_THREADS)
                {
                    int idx = row_base8 + j;
                    uint4 pack = tp_wire_pack_u4<py_dtype>(partial_y, (size_t)idx);
                    #pragma unroll
                    for (int r = 0; r < NRANKS; ++r)
                    {
                        if (r == rank) continue;
                        ((uint4*)(peers.ptr[r] + remote_inbox_off))[idx] = pack;
                    }
                }
            }
        }
    }
    __syncthreads();

    __shared__ uint32_t s_cmask;
    if (t == 0)
        s_cmask = p2p_sync_block<NRANKS>(ctx, peers, sig_off, rank, slot, blk, stage, contributor, abort_flag);
    __syncthreads();
    if (*abort_flag) return;
    const uint32_t cmask = s_cmask;

    const int warp_id = t >> 5;
    const int lane_id = t & 31;
    __shared__ float s_warp_sum[NUM_WARPS];
    uint8_t* local_base = peers.ptr[rank];

    for (int row = blk; row < rows; row += nblk)
    {
        const int row_base8 = row * d8;
        const size_t row_off = (size_t)row * (size_t)dim;

        if (single_col)
        {
            float acc[8];
            float sq_y = 0.0f;
            if (t < d8)
            {
                p2p_reduce_idx_8f<py_dtype, NRANKS>(local_base, partial_y, slot, rank, cmask, row_base8 + t, cache_py, cached_py, acc);
                tp_wire_round_8f<py_dtype>(acc);
                #pragma unroll
                for (int k = 0; k < 8; ++k) sq_y = fmaf(acc[k], acc[k], sq_y);
            }
            float rsum_y = p2p_block_sum<NUM_WARPS>(sq_y, warp_id, lane_id, s_warp_sum);
            float rmf_post = rsqrtf(rsum_y / (float)dim + post_eps) * post_scale;

            float xv[8];
            float sq_x = 0.0f;
            if (t < d8)
            {
                p2p_apply_weight_8f(acc, post_w, t, post_w_mode, post_bias, rmf_post);
                p2p_add_resid_8f(residual_x, row_off, t, res_fp16, acc, xv);
                if (has_next)
                {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) sq_x = fmaf(xv[k], xv[k], sq_x);
                }
            }
            if (has_next)
            {
                __syncthreads();
                float rsum_x = p2p_block_sum<NUM_WARPS>(sq_x, warp_id, lane_id, s_warp_sum);
                float rmf_pre = rsqrtf(rsum_x / (float)dim + pre_eps) * pre_scale;
                if (t < d8)
                {
                    p2p_apply_weight_8f(xv, pre_w, t, pre_w_mode, pre_bias, rmf_pre);
                    p2p_store_norm_out_8f(y_next, row_off, t, out_fp32, xv);
                }
            }
        }
        else
        {
            float sq_y = 0.0f;
            for (int j = t; j < d8; j += BLOCK_THREADS)
            {
                float acc[8];
                p2p_reduce_idx_8f<py_dtype, NRANKS>(local_base, partial_y, slot, rank, cmask, row_base8 + j, false, cached_py, acc);
                tp_wire_round_8f<py_dtype>(acc);
                #pragma unroll
                for (int k = 0; k < 8; ++k) sq_y = fmaf(acc[k], acc[k], sq_y);
            }
            float rsum_y = p2p_block_sum<NUM_WARPS>(sq_y, warp_id, lane_id, s_warp_sum);
            float rmf_post = rsqrtf(rsum_y / (float)dim + post_eps) * post_scale;

            float sq_x = 0.0f;
            for (int j = t; j < d8; j += BLOCK_THREADS)
            {
                float acc[8], xv[8];
                p2p_reduce_idx_8f<py_dtype, NRANKS>(local_base, partial_y, slot, rank, cmask, row_base8 + j, false, cached_py, acc);
                tp_wire_round_8f<py_dtype>(acc);
                p2p_apply_weight_8f(acc, post_w, j, post_w_mode, post_bias, rmf_post);
                p2p_add_resid_8f(residual_x, row_off, j, res_fp16, acc, xv);
                if (has_next)
                {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) sq_x = fmaf(xv[k], xv[k], sq_x);
                }
            }
            if (has_next)
            {
                __syncthreads();
                float rsum_x = p2p_block_sum<NUM_WARPS>(sq_x, warp_id, lane_id, s_warp_sum);
                float rmf_pre = rsqrtf(rsum_x / (float)dim + pre_eps) * pre_scale;
                for (int j = t; j < d8; j += BLOCK_THREADS)
                {
                    float xv[8];
                    p2p_load_resid_8f(residual_x, row_off, j, res_fp16, xv);
                    p2p_apply_weight_8f(xv, pre_w, j, pre_w_mode, pre_bias, rmf_pre);
                    p2p_store_norm_out_8f(y_next, row_off, j, out_fp32, xv);
                }
            }
        }

        if (row + nblk < rows)
            __syncthreads();
    }
}

static inline int get_norm_w_mode(
    const c10::optional<at::Tensor>& w, int dim, const uint8_t*& w_ptr, const char* tag
)
{
    w_ptr = nullptr;
    if (!w.has_value()) return 0;
    const at::Tensor& wt = w.value();
    check_aligned_contig(wt, tag, "norm_w");
    TORCH_CHECK((int)wt.numel() == dim, tag, ": norm_w length mismatch");
    w_ptr = (const uint8_t*)wt.data_ptr();
    if (wt.dtype() == at::kHalf) return 1;
    if (wt.dtype() == at::kBFloat16) return 2;
    TORCH_CHECK(false, tag, ": unsupported norm weight dtype");
}

} // namespace

bool cuda_p2p_can_access(int device, int peer)
{
    if (device == peer) return true;
    int can = 0;
    cudaError_t cr = cudaDeviceCanAccessPeer(&can, device, peer);
    p2p_consume_error(cr);
    return (cr == cudaSuccess) && (can != 0);
}

bool cuda_p2p_enable_access(int device, int peer)
{
    if (device == peer) return true;
    const at::cuda::OptionalCUDAGuard device_guard(device);
    cudaError_t cr = cudaDeviceEnablePeerAccess(peer, 0);
    p2p_consume_error(cr);
    return (cr == cudaSuccess || cr == cudaErrorPeerAccessAlreadyEnabled);
}

std::tuple<uintptr_t, std::string> cuda_p2p_alloc_and_export(int device, size_t nbytes)
{
    const at::cuda::OptionalCUDAGuard device_guard(device);
    void* ptr = nullptr;
    cudaError_t cr = cudaMalloc(&ptr, nbytes);
    p2p_consume_error(cr);
    TORCH_CHECK(cr == cudaSuccess && ptr != nullptr, "cudaMalloc(", nbytes, ") failed: ", cudaGetErrorString(cr));

    cr = cudaMemset(ptr, 0, nbytes);
    p2p_consume_error(cr);
    if (cr != cudaSuccess)
    {
        cudaFree(ptr);
        TORCH_CHECK(false, "cudaMemset failed: ", cudaGetErrorString(cr));
    }
    cr = cudaDeviceSynchronize();
    p2p_consume_error(cr);

    cudaIpcMemHandle_t handle {};
    cr = cudaIpcGetMemHandle(&handle, ptr);
    p2p_consume_error(cr);
    if (cr != cudaSuccess)
    {
        cudaFree(ptr);
        TORCH_CHECK(false, "cudaIpcGetMemHandle failed: ", cudaGetErrorString(cr));
    }

    std::string handle_bytes(reinterpret_cast<const char*>(&handle), sizeof(cudaIpcMemHandle_t));
    return std::make_tuple(reinterpret_cast<uintptr_t>(ptr), handle_bytes);
}

uintptr_t cuda_p2p_open_handle(int device, const std::string& handle_bytes)
{
    TORCH_CHECK(handle_bytes.size() == sizeof(cudaIpcMemHandle_t), "cuda_p2p_open_handle: invalid handle size");
    const at::cuda::OptionalCUDAGuard device_guard(device);
    cudaIpcMemHandle_t handle {};
    std::memcpy(&handle, handle_bytes.data(), sizeof(cudaIpcMemHandle_t));
    void* ptr = nullptr;
    cudaError_t cr = cudaIpcOpenMemHandle(&ptr, handle, cudaIpcMemLazyEnablePeerAccess);
    p2p_consume_error(cr);
    TORCH_CHECK(cr == cudaSuccess && ptr != nullptr, "cudaIpcOpenMemHandle failed: ", cudaGetErrorString(cr));
    return reinterpret_cast<uintptr_t>(ptr);
}

void cuda_p2p_close_handle(int device, uintptr_t ptr)
{
    if (!ptr) return;
    const at::cuda::OptionalCUDAGuard device_guard(device);
    cudaError_t cr = cudaIpcCloseMemHandle(reinterpret_cast<void*>(ptr));
    p2p_consume_error(cr);
}

void cuda_p2p_free(int device, uintptr_t ptr)
{
    if (!ptr) return;
    const at::cuda::OptionalCUDAGuard device_guard(device);
    cudaError_t cr = cudaFree(reinterpret_cast<void*>(ptr));
    p2p_consume_error(cr);
}

bool cuda_p2p_push_canary(
    int device,
    int world_size,
    int rank,
    const std::vector<uintptr_t>& peer_ptrs,
    size_t canary_offset
)
{
    if (world_size < 2 || world_size > P2P_MAX_RANKS) return false;
    const at::cuda::OptionalCUDAGuard device_guard(device);
    P2PPeerPtrs pp = make_peer_ptrs(peer_ptrs, world_size);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    p2p_push_canary_kernel<<<1, 1, 0, stream>>>(pp, canary_offset, world_size, rank);
    cudaError_t cr = cudaStreamSynchronize(stream);
    p2p_consume_error(cr);
    return cr == cudaSuccess;
}

bool cuda_p2p_verify_canaries(
    int device,
    int world_size,
    uintptr_t local_ptr,
    size_t canary_offset
)
{
    if (world_size < 2 || world_size > P2P_MAX_RANKS || !local_ptr) return false;
    const at::cuda::OptionalCUDAGuard device_guard(device);
    uint32_t* d_ok = nullptr;
    cudaError_t cr = cudaMalloc(&d_ok, sizeof(uint32_t));
    p2p_consume_error(cr);
    if (cr != cudaSuccess || !d_ok) return false;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    p2p_verify_canary_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(local_ptr), canary_offset, world_size, d_ok
    );
    cr = cudaStreamSynchronize(stream);
    p2p_consume_error(cr);
    uint32_t h_ok = 0;
    if (cr == cudaSuccess)
    {
        cr = cudaMemcpy(&h_ok, d_ok, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        p2p_consume_error(cr);
    }
    cudaFree(d_ok);
    return (cr == cudaSuccess) && (h_ok == 1u);
}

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
)
{
    const at::cuda::OptionalCUDAGuard device_guard(this_device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    pg_check_timeout(ctx);

    const size_t total_numel = (size_t)tensor.numel();
    if (!total_numel) return stage;
    check_aligned_contig(tensor, "pg_all_reduce_p2p", "tensor");
    TORCH_CHECK(total_numel % 8 == 0, "pg_all_reduce_p2p: numel must be multiple of 8");
    TORCH_CHECK(world_size >= 2 && world_size <= P2P_MAX_RANKS, "pg_all_reduce_p2p: unsupported world_size");
    TORCH_CHECK(rank >= 0 && rank < world_size, "pg_all_reduce_p2p: rank out of range");

    PGContext* ctx_d = (PGContext*)ctx_dev;
    P2PPeerPtrs pp = make_peer_ptrs_raw(p0, p1, p2, p3, world_size, "pg_all_reduce_p2p");
    uint8_t* base_data = (uint8_t*)tensor.data_ptr();
    uint32_t* abort_flag_ptr = (uint32_t*)abort_flag.data_ptr();

    int mode = -1;
    size_t elem_bytes = 2;
    if (tensor.dtype() == at::kFloat) { mode = TP_WIRE_FLOAT; elem_bytes = 4; }
    else if (tensor.dtype() == at::kHalf) { mode = TP_WIRE_HALF; elem_bytes = 2; }
    else if (tensor.dtype() == at::kBFloat16) { mode = TP_WIRE_BF16; elem_bytes = 2; }
    else TORCH_CHECK(false, "pg_all_reduce_p2p: Unknown dtype");

    const size_t max_chunk_elems = (P2P_REDUCE_SLOT_BYTES / 2) & ~size_t(7);
    size_t offset_elems = 0;

    while (offset_elems < total_numel)
    {
        const size_t chunk_elems = std::min(total_numel - offset_elems, max_chunk_elems);
        const int n8 = (int)(chunk_elems >> 3);
        uint8_t* chunk_ptr = base_data + offset_elems * elem_bytes;

        const int nblk = (n8 <= 1024) ? 1 : (n8 <= 4096 ? 4 : (n8 <= 8192 ? 8 : P2P_MAX_BLOCKS));
        const bool use_1024 = (n8 <= 16384);

        #define LAUNCH_P2P_AR(DTYPE) \
            do { \
                if (use_1024) { \
                    if (world_size == 2)      pg_all_reduce_p2p_kernel<DTYPE, 2, 1024><<<nblk, 1024, 0, stream>>>(ctx_d, pp, chunk_ptr, n8, rank, stage, contributor, abort_flag_ptr); \
                    else if (world_size == 3) pg_all_reduce_p2p_kernel<DTYPE, 3, 1024><<<nblk, 1024, 0, stream>>>(ctx_d, pp, chunk_ptr, n8, rank, stage, contributor, abort_flag_ptr); \
                    else                      pg_all_reduce_p2p_kernel<DTYPE, 4, 1024><<<nblk, 1024, 0, stream>>>(ctx_d, pp, chunk_ptr, n8, rank, stage, contributor, abort_flag_ptr); \
                } else { \
                    if (world_size == 2)      pg_all_reduce_p2p_kernel<DTYPE, 2, 512><<<nblk, 512, 0, stream>>>(ctx_d, pp, chunk_ptr, n8, rank, stage, contributor, abort_flag_ptr); \
                    else if (world_size == 3) pg_all_reduce_p2p_kernel<DTYPE, 3, 512><<<nblk, 512, 0, stream>>>(ctx_d, pp, chunk_ptr, n8, rank, stage, contributor, abort_flag_ptr); \
                    else                      pg_all_reduce_p2p_kernel<DTYPE, 4, 512><<<nblk, 512, 0, stream>>>(ctx_d, pp, chunk_ptr, n8, rank, stage, contributor, abort_flag_ptr); \
                } \
            } while (0)

        if (mode == TP_WIRE_FLOAT) LAUNCH_P2P_AR(TP_WIRE_FLOAT);
        else if (mode == TP_WIRE_HALF) LAUNCH_P2P_AR(TP_WIRE_HALF);
        else LAUNCH_P2P_AR(TP_WIRE_BF16);
        #undef LAUNCH_P2P_AR

        stage = p2p_next_stage(stage);
        offset_elems += chunk_elems;
    }

    cuda_check(cudaPeekAtLastError());
    return stage;
}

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
)
{
    const at::cuda::OptionalCUDAGuard device_guard(this_device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    pg_check_timeout(ctx);

    const size_t numel = (size_t)partial_y.numel();
    if (!numel) return stage;
    const char* tag = "pg_all_reduce_p2p_resid_rmsnorm";
    check_aligned_contig(partial_y, tag, "partial_y");
    check_aligned_contig(residual_x, tag, "residual_x");
    check_aligned_contig(y_norm, tag, "y_norm");
    const int dim = (int)partial_y.size(-1);
    const int rows = (int)(numel / (size_t)dim);
    TORCH_CHECK(dim % 8 == 0, tag, ": dim must be multiple of 8");
    TORCH_CHECK(numel * 2 <= P2P_REDUCE_SLOT_BYTES, tag, ": payload exceeds slot size");
    TORCH_CHECK((size_t)residual_x.numel() == numel && (int)residual_x.size(-1) == dim, tag, ": residual_x shape mismatch");
    TORCH_CHECK((size_t)y_norm.numel() == numel && (int)y_norm.size(-1) == dim, tag, ": y_norm shape mismatch");
    TORCH_CHECK(world_size >= 2 && world_size <= P2P_MAX_RANKS, tag, ": unsupported world_size");
    TORCH_CHECK(rank >= 0 && rank < world_size, tag, ": rank out of range");
    TORCH_CHECK(residual_x.dtype() == at::kFloat || residual_x.dtype() == at::kHalf, tag, ": bad residual_x dtype");
    TORCH_CHECK(y_norm.dtype() == at::kFloat || y_norm.dtype() == at::kHalf, tag, ": bad y_norm dtype");

    const int res_fp16 = (residual_x.dtype() == at::kHalf) ? 1 : 0;
    const int out_fp32 = (y_norm.dtype() == at::kFloat) ? 1 : 0;
    const uint8_t* w_ptr = nullptr;
    const int w_mode = get_norm_w_mode(norm_w, dim, w_ptr, tag);

    PGContext* ctx_d = (PGContext*)ctx_dev;
    P2PPeerPtrs pp = make_peer_ptrs_raw(p0, p1, p2, p3, world_size, tag);
    const uint8_t* py_ptr = (const uint8_t*)partial_y.data_ptr();
    uint8_t* rx_ptr = (uint8_t*)residual_x.data_ptr();
    uint8_t* yn_ptr = (uint8_t*)y_norm.data_ptr();
    uint32_t* abort_flag_ptr = (uint32_t*)abort_flag.data_ptr();

    const int nblk = (rows < P2P_MAX_BLOCKS) ? rows : P2P_MAX_BLOCKS;

    #define LAUNCH_P2P_FUSED(DTYPE) \
        do { \
            if (world_size == 2)      pg_all_reduce_p2p_resid_rmsnorm_kernel<DTYPE, 2><<<nblk, 1024, 0, stream>>>(ctx_d, pp, py_ptr, rx_ptr, w_ptr, yn_ptr, rows, dim, eps, constant_bias, constant_scale, res_fp16, w_mode, out_fp32, rank, stage, contributor, abort_flag_ptr); \
            else if (world_size == 3) pg_all_reduce_p2p_resid_rmsnorm_kernel<DTYPE, 3><<<nblk, 1024, 0, stream>>>(ctx_d, pp, py_ptr, rx_ptr, w_ptr, yn_ptr, rows, dim, eps, constant_bias, constant_scale, res_fp16, w_mode, out_fp32, rank, stage, contributor, abort_flag_ptr); \
            else                      pg_all_reduce_p2p_resid_rmsnorm_kernel<DTYPE, 4><<<nblk, 1024, 0, stream>>>(ctx_d, pp, py_ptr, rx_ptr, w_ptr, yn_ptr, rows, dim, eps, constant_bias, constant_scale, res_fp16, w_mode, out_fp32, rank, stage, contributor, abort_flag_ptr); \
        } while (0)

    if (partial_y.dtype() == at::kFloat) LAUNCH_P2P_FUSED(TP_WIRE_FLOAT);
    else if (partial_y.dtype() == at::kHalf) LAUNCH_P2P_FUSED(TP_WIRE_HALF);
    else if (partial_y.dtype() == at::kBFloat16) LAUNCH_P2P_FUSED(TP_WIRE_BF16);
    else TORCH_CHECK(false, tag, ": Unknown partial_y dtype");
    #undef LAUNCH_P2P_FUSED

    cuda_check(cudaPeekAtLastError());
    return p2p_next_stage(stage);
}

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
)
{
    const at::cuda::OptionalCUDAGuard device_guard(this_device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    pg_check_timeout(ctx);

    const size_t numel = (size_t)partial_y.numel();
    if (!numel) return stage;
    const char* tag = "pg_all_reduce_p2p_post_rmsnorm";
    check_aligned_contig(partial_y, tag, "partial_y");
    check_aligned_contig(residual_x, tag, "residual_x");
    const int dim = (int)partial_y.size(-1);
    const int rows = (int)(numel / (size_t)dim);
    TORCH_CHECK(dim % 8 == 0, tag, ": dim must be multiple of 8");
    TORCH_CHECK(numel * 2 <= P2P_REDUCE_SLOT_BYTES, tag, ": payload exceeds slot size");
    TORCH_CHECK((size_t)residual_x.numel() == numel && (int)residual_x.size(-1) == dim, tag, ": residual_x shape mismatch");
    TORCH_CHECK(world_size >= 2 && world_size <= P2P_MAX_RANKS, tag, ": unsupported world_size");
    TORCH_CHECK(rank >= 0 && rank < world_size, tag, ": rank out of range");
    TORCH_CHECK(residual_x.dtype() == at::kFloat || residual_x.dtype() == at::kHalf, tag, ": bad residual_x dtype");

    const int res_fp16 = (residual_x.dtype() == at::kHalf) ? 1 : 0;
    const uint8_t* post_w_ptr = nullptr;
    const int post_w_mode = get_norm_w_mode(post_w, dim, post_w_ptr, tag);

    const int has_next = y_next.has_value() ? 1 : 0;
    const uint8_t* pre_w_ptr = nullptr;
    int pre_w_mode = 0;
    uint8_t* yn_ptr = nullptr;
    int out_fp32 = 0;
    if (has_next)
    {
        const at::Tensor& ynt = y_next.value();
        check_aligned_contig(ynt, tag, "y_next");
        TORCH_CHECK((size_t)ynt.numel() == numel && (int)ynt.size(-1) == dim, tag, ": y_next shape mismatch");
        TORCH_CHECK(ynt.dtype() == at::kFloat || ynt.dtype() == at::kHalf, tag, ": bad y_next dtype");
        out_fp32 = (ynt.dtype() == at::kFloat) ? 1 : 0;
        yn_ptr = (uint8_t*)ynt.data_ptr();
        pre_w_mode = get_norm_w_mode(pre_w, dim, pre_w_ptr, tag);
    }

    PGContext* ctx_d = (PGContext*)ctx_dev;
    P2PPeerPtrs pp = make_peer_ptrs_raw(p0, p1, p2, p3, world_size, tag);
    const uint8_t* py_ptr = (const uint8_t*)partial_y.data_ptr();
    uint8_t* rx_ptr = (uint8_t*)residual_x.data_ptr();
    uint32_t* abort_flag_ptr = (uint32_t*)abort_flag.data_ptr();

    const int nblk = (rows < P2P_MAX_BLOCKS) ? rows : P2P_MAX_BLOCKS;

    #define LAUNCH_P2P_POST(DTYPE) \
        do { \
            if (world_size == 2)      pg_all_reduce_p2p_post_rmsnorm_kernel<DTYPE, 2><<<nblk, 1024, 0, stream>>>(ctx_d, pp, py_ptr, rx_ptr, post_w_ptr, post_eps, post_bias, post_scale, post_w_mode, pre_w_ptr, yn_ptr, pre_eps, pre_bias, pre_scale, pre_w_mode, has_next, res_fp16, out_fp32, rows, dim, rank, stage, contributor, abort_flag_ptr); \
            else if (world_size == 3) pg_all_reduce_p2p_post_rmsnorm_kernel<DTYPE, 3><<<nblk, 1024, 0, stream>>>(ctx_d, pp, py_ptr, rx_ptr, post_w_ptr, post_eps, post_bias, post_scale, post_w_mode, pre_w_ptr, yn_ptr, pre_eps, pre_bias, pre_scale, pre_w_mode, has_next, res_fp16, out_fp32, rows, dim, rank, stage, contributor, abort_flag_ptr); \
            else                      pg_all_reduce_p2p_post_rmsnorm_kernel<DTYPE, 4><<<nblk, 1024, 0, stream>>>(ctx_d, pp, py_ptr, rx_ptr, post_w_ptr, post_eps, post_bias, post_scale, post_w_mode, pre_w_ptr, yn_ptr, pre_eps, pre_bias, pre_scale, pre_w_mode, has_next, res_fp16, out_fp32, rows, dim, rank, stage, contributor, abort_flag_ptr); \
        } while (0)

    if (partial_y.dtype() == at::kFloat) LAUNCH_P2P_POST(TP_WIRE_FLOAT);
    else if (partial_y.dtype() == at::kHalf) LAUNCH_P2P_POST(TP_WIRE_HALF);
    else if (partial_y.dtype() == at::kBFloat16) LAUNCH_P2P_POST(TP_WIRE_BF16);
    else TORCH_CHECK(false, tag, ": Unknown partial_y dtype");
    #undef LAUNCH_P2P_POST

    cuda_check(cudaPeekAtLastError());
    return p2p_next_stage(stage);
}

#endif
