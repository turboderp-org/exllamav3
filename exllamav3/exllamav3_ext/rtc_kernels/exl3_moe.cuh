// Runtime-compiled (NVRTC & hipRTC) fused EXL3 MoE prefill + gather + row-packing kernels.
// Zero system headers.
//
// Required compile-time defines (-D):
//   KERNEL_KIND :
//     0 -> exl3_moe_rtc             (fused MoE MLP, specialized per (Kg, Ku, Kd, cb, m_tile, n_tile))
//     1 -> exl3_moe_gather_rtc      (deterministic top-k reduction)
//     2 -> exl3_moe_rows_rtc        (ragged row gather)
//     3 -> exl3_moe_rows_padded_rtc (padded row gather)
//
//   For KERNEL_KIND == 0:
//     K_GATE, K_HALF_G, K_UP, K_HALF_U, K_DOWN, K_HALF_D : bitrate specs for gate/up/down
//     K_CB       : 1 (mcg) or 2 (mul1)
//     K_MTILE    : 16, 32, or 64
//     K_NTILE    : 128 or 256
//     K_PIPE     : 0 or 1 (RDNA only: pipelined FP16 WMMA mainloop)
//     K_PIPE_I8  : 0 or 1 (RDNA only: pipelined INT8 WMMA mainloop)
//   For KERNEL_KIND 1..3:
//     K_VEC      : 0 or 1

#include "rtc_compat.cuh"

#define RTC_MOE_TILESIZE_K   32
#define RTC_MOE_SH_STAGES    3
#define RTC_MOE_FRAG_STAGES  3
#define RTC_MOE_GATHER_MAX_TOPK 32
#define RTC_MOE_ROWS_THREADS 128

#if KERNEL_KIND == 0

#if RTC_ROCM
    #if K_PIPE_I8
        #include "rtc_kernels/exl3_moe_inner_i8_rdna.cuh"
    #elif K_PIPE
        #include "rtc_kernels/exl3_moe_inner_rdna.cuh"
    #else
        #include "rtc_kernels/exl3_gemm_inner_rdna.cuh"
    #endif
    #ifndef RTC_EXL3_MOE_PIPE_WPE
        #define RTC_EXL3_MOE_PIPE_WPE 8
    #endif
    #define RTC_EXL3_MOE_KERNEL_ATTR __attribute__((amdgpu_waves_per_eu((K_PIPE || K_PIPE_I8) ? RTC_EXL3_MOE_PIPE_WPE : 1)))
#else
    #include "rtc_kernels/exl3_gemm_inner_cuda.cuh"
    #define RTC_EXL3_MOE_KERNEL_ATTR
#endif

#if !RTC_ROCM || (!K_PIPE && !K_PIPE_I8)
template <int bits, bool half_k, int cb, int MT, int N_TILE>
RTC_INLINE void moe_gemm_tile_rtc
(
    const rtc_half* __restrict__ in_addr,
    const u16* __restrict__ trellis,
    rtc_half* __restrict__ out_addr,
    const int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks
)
{
    constexpr int FS = (MT >= 64) ? 2 : RTC_MOE_FRAG_STAGES;
    exl3_gemm_kernel_inner_rtc
    <bits, half_k, false, cb, MT, RTC_MOE_TILESIZE_K, N_TILE, RTC_MOE_SH_STAGES, FS, false>
    (in_addr, trellis, out_addr, RTC_MIN(size_m, MT), size_k, size_n, locks, nullptr);
}

template <int bits, bool half_k, int cb, int M_TILE, int N_TILE>
RTC_INLINE void moe_gemm_rows_rtc
(
    const rtc_half* in_addr,
    rtc_half* out_addr,
    const u16* trellis,
    int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks
)
{
    while (size_m > 0)
    {
        int tm;
#if !RTC_ROCM
        if constexpr (M_TILE >= 64)
        {
            if (size_m > 32)      { moe_gemm_tile_rtc<bits, half_k, cb, 64, N_TILE>(in_addr, trellis, out_addr, size_m, size_k, size_n, locks); tm = 64; }
            else if (size_m > 16) { moe_gemm_tile_rtc<bits, half_k, cb, 32, N_TILE>(in_addr, trellis, out_addr, size_m, size_k, size_n, locks); tm = 32; }
            else                  { moe_gemm_tile_rtc<bits, half_k, cb, 16, N_TILE>(in_addr, trellis, out_addr, size_m, size_k, size_n, locks); tm = 16; }
        }
        else if constexpr (M_TILE == 32)
        {
            if (size_m > 16)      { moe_gemm_tile_rtc<bits, half_k, cb, 32, N_TILE>(in_addr, trellis, out_addr, size_m, size_k, size_n, locks); tm = 32; }
            else                  { moe_gemm_tile_rtc<bits, half_k, cb, 16, N_TILE>(in_addr, trellis, out_addr, size_m, size_k, size_n, locks); tm = 16; }
        }
        else
#endif
        {
            moe_gemm_tile_rtc<bits, half_k, cb, 16, N_TILE>(in_addr, trellis, out_addr, size_m, size_k, size_n, locks);
            tm = 16;
        }
        in_addr += tm * size_k;
        out_addr += tm * size_n;
        size_m -= tm;
    }
}
#endif

#if RTC_ROCM && K_PIPE
#ifndef K_PIPE_OPT
    #define K_PIPE_OPT 0
#endif
template <int bits, bool half_k, int cb, int N_TILE>
RTC_INLINE void moe_gemm_rows_pipe_rtc
(
    const rtc_half* in_addr,
    const u16* trellis,
    rtc_half* out_addr,
    int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks
)
{
    constexpr int PB = half_k ? RTC_EXL3_HALF_BITS(bits) : bits;
    constexpr bool OPT = (K_PIPE_OPT != 0) && (N_TILE == 128) && !half_k;
    while (size_m > 0)
    {
        int tm;
        if constexpr (OPT)
        {
            if (size_m > 96)      { rtc_moe_pipe::moe_gemm_pipe<PB, cb, 8, RTC_MOE_TILESIZE_K, N_TILE, true>(in_addr, trellis, out_addr, RTC_MIN(size_m, 128), size_k, size_n, locks); tm = 128; }
            else if (size_m > 80) { rtc_moe_pipe::moe_gemm_pipe<PB, cb, 6, RTC_MOE_TILESIZE_K, N_TILE, true>(in_addr, trellis, out_addr, RTC_MIN(size_m, 96), size_k, size_n, locks); tm = 96; }
            else if (size_m > 64) { rtc_moe_pipe::moe_gemm_pipe<PB, cb, 5, RTC_MOE_TILESIZE_K, N_TILE, true>(in_addr, trellis, out_addr, RTC_MIN(size_m, 80), size_k, size_n, locks); tm = 80; }
            else if (size_m > 48) { rtc_moe_pipe::moe_gemm_pipe<PB, cb, 4, RTC_MOE_TILESIZE_K, N_TILE, true>(in_addr, trellis, out_addr, RTC_MIN(size_m, 64), size_k, size_n, locks); tm = 64; }
            else if (size_m > 32) { rtc_moe_pipe::moe_gemm_pipe<PB, cb, 3, RTC_MOE_TILESIZE_K, N_TILE, true>(in_addr, trellis, out_addr, RTC_MIN(size_m, 48), size_k, size_n, locks); tm = 48; }
            else if (size_m > 16) { rtc_moe_pipe::moe_gemm_pipe<PB, cb, 2, RTC_MOE_TILESIZE_K, N_TILE, true>(in_addr, trellis, out_addr, RTC_MIN(size_m, 32), size_k, size_n, locks); tm = 32; }
            else                  { rtc_moe_pipe::moe_gemm_pipe<PB, cb, 1, RTC_MOE_TILESIZE_K, N_TILE, true>(in_addr, trellis, out_addr, RTC_MIN(size_m, 16), size_k, size_n, locks); tm = 16; }
        }
        else
        {
            if (size_m > 48)      { rtc_moe_pipe::moe_gemm_pipe<PB, cb, 4, RTC_MOE_TILESIZE_K, N_TILE>(in_addr, trellis, out_addr, RTC_MIN(size_m, 64), size_k, size_n, locks); tm = 64; }
            else if (size_m > 32) { rtc_moe_pipe::moe_gemm_pipe<PB, cb, 3, RTC_MOE_TILESIZE_K, N_TILE>(in_addr, trellis, out_addr, RTC_MIN(size_m, 48), size_k, size_n, locks); tm = 48; }
            else if (size_m > 16) { rtc_moe_pipe::moe_gemm_pipe<PB, cb, 2, RTC_MOE_TILESIZE_K, N_TILE>(in_addr, trellis, out_addr, RTC_MIN(size_m, 32), size_k, size_n, locks); tm = 32; }
            else                  { rtc_moe_pipe::moe_gemm_pipe<PB, cb, 1, RTC_MOE_TILESIZE_K, N_TILE>(in_addr, trellis, out_addr, RTC_MIN(size_m, 16), size_k, size_n, locks); tm = 16; }
        }
        in_addr += tm * size_k;
        out_addr += tm * size_n;
        size_m -= tm;
    }
}
#endif

#if RTC_ROCM && K_PIPE_I8
template <int bits, bool half_k, int N_TILE>
RTC_INLINE void moe_gemm_rows_pipe_i8_rtc
(
    const rtc_half* in_addr,
    const u16* trellis,
    rtc_half* out_addr,
    int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks
)
{
    constexpr int PB = half_k ? RTC_EXL3_HALF_BITS(bits) : bits;
    while (size_m > 0)
    {
        int tm;
        if (size_m > 48)      { rtc_moe_pipe_i8::moe_gemm_pipe_i8<PB, 4, RTC_MOE_TILESIZE_K, N_TILE>(in_addr, trellis, out_addr, RTC_MIN(size_m, 64), size_k, size_n, locks); tm = 64; }
        else if (size_m > 32) { rtc_moe_pipe_i8::moe_gemm_pipe_i8<PB, 3, RTC_MOE_TILESIZE_K, N_TILE>(in_addr, trellis, out_addr, RTC_MIN(size_m, 48), size_k, size_n, locks); tm = 48; }
        else if (size_m > 16) { rtc_moe_pipe_i8::moe_gemm_pipe_i8<PB, 2, RTC_MOE_TILESIZE_K, N_TILE>(in_addr, trellis, out_addr, RTC_MIN(size_m, 32), size_k, size_n, locks); tm = 32; }
        else                  { rtc_moe_pipe_i8::moe_gemm_pipe_i8<PB, 1, RTC_MOE_TILESIZE_K, N_TILE>(in_addr, trellis, out_addr, RTC_MIN(size_m, 16), size_k, size_n, locks); tm = 16; }
        in_addr += tm * size_k;
        out_addr += tm * size_n;
        size_m -= tm;
    }
}
#endif

extern "C" __global__ __launch_bounds__(RTC_EXL3_GEMM_BASE_THREADS * RTC_MOE_TILESIZE_K / 16)
RTC_EXL3_MOE_KERNEL_ATTR
void exl3_moe_rtc
(
    const rtc_half* __restrict__ hidden_state,
    rtc_half* __restrict__ temp_state_g,
    rtc_half* __restrict__ temp_state_u,
    rtc_half* __restrict__ temp_intermediate_g,
    rtc_half* __restrict__ temp_intermediate_u,
    float* __restrict__ output_state,

    const u16** __restrict__ gate_trellis,
    const rtc_half** __restrict__ gate_suh,
    const rtc_half** __restrict__ gate_svh,
    const u16** __restrict__ up_trellis,
    const rtc_half** __restrict__ up_suh,
    const rtc_half** __restrict__ up_svh,
    const u16** __restrict__ down_trellis,
    const rtc_half** __restrict__ down_suh,
    const rtc_half** __restrict__ down_svh,

    const i64* __restrict__ expert_count,
    const i64* __restrict__ token_sorted,
    const rtc_half* __restrict__ weight_sorted,

    const int hidden_dim,
    const int intermediate_dim,
    const int num_experts,
    const int num_experts_per_tok,
    const int max_tokens_per_expert,
    const int concurrency,
    const float act_limit,
    const float act_limit2,
    const int act_function,
    const int K_gate_rt,
    const int K_up_rt,
    const int K_down_rt,

    int* __restrict__ locks,

    float* __restrict__ output_scratch,
    const i64* __restrict__ fused_base,

    const int count_lo,
    const int count_hi,

    const int* __restrict__ order,
    const int num_order
)
{
    (void) num_experts_per_tok;
    (void) concurrency;
    (void) K_gate_rt;
    (void) K_up_rt;
    (void) K_down_rt;

    extern __shared__ uint4 shared_raw[];
    float* sh_scatter = (float*) shared_raw;

    const int group_idx = blockIdx.z;
    const int block_idx = blockIdx.x;
    const int group_size = gridDim.x;
    const int num_groups = gridDim.z;
    constexpr int block_threads = RTC_EXL3_GEMM_BASE_THREADS * RTC_MOE_TILESIZE_K / 16;
    const int group_threads = group_size * block_threads;
    const int warp_id = threadIdx.x / 32;
    const int warps_per_group = group_threads / 32;
    constexpr int warps_per_block = block_threads / 32;
    const int warp_idx0 = block_idx * warps_per_block + warp_id;

    temp_state_g += group_idx * max_tokens_per_expert * hidden_dim;
    temp_state_u += group_idx * max_tokens_per_expert * hidden_dim;
    temp_intermediate_g += group_idx * max_tokens_per_expert * intermediate_dim;
    temp_intermediate_u += group_idx * max_tokens_per_expert * intermediate_dim;

    int* barrier_counters_sense = locks + RTC_BARRIER_LOCKS_OFFSET;
    int* sched = locks + RTC_MOE_SCHED_OFFSET;
    locks += group_idx * RTC_MAX(hidden_dim, intermediate_dim) / 128;

    int ticket = group_idx;
    int start = 0;
    int end = 0;
    int expert_idx = 0;
    int expert_idx_assign = 0;

    for (;;)
    {
        int token_count = 0;
        if (order)
        {
            if (ticket >= num_order) break;
            expert_idx = order[ticket];
            start = 0;
            for (int i = 0; i < expert_idx; ++i) start += (int) expert_count[i];
            token_count = (int) expert_count[expert_idx];
            end = start + token_count;
        }
        else
        {
            bool found = false;
            for (; expert_idx < num_experts; ++expert_idx)
            {
                start = end;
                end += (int) expert_count[expert_idx];
                token_count = end - start;
                if (token_count == 0) continue;
                if (token_count > max_tokens_per_expert) continue;
                if (token_count < count_lo || token_count > count_hi) continue;
                if (expert_idx_assign++ != ticket) continue;
                found = true;
                break;
            }
            if (!found) break;
        }

        const u16* exp_gate_trellis = gate_trellis[expert_idx];
        const rtc_half* exp_gate_suh = gate_suh[expert_idx];
        const rtc_half* exp_gate_svh = gate_svh[expert_idx];
        const u16* exp_up_trellis = up_trellis[expert_idx];
        const rtc_half* exp_up_suh = up_suh[expert_idx];
        const rtc_half* exp_up_svh = up_svh[expert_idx];
        const u16* exp_down_trellis = down_trellis[expert_idx];
        const rtc_half* exp_down_suh = down_suh[expert_idx];
        const rtc_half* exp_down_svh = down_svh[expert_idx];

        const bool gated = act_function != RTC_ACT_RELU2_NOGATE && act_function != RTC_ACT_CLAMPED_RELU2_NOGATE;

        // Gather + input Hadamard for gate & up
        {
            const int warps_per_token = hidden_dim / 128;
            const i64* top_x = token_sorted + start;
#if RTC_ROCM && K_PIPE_I8
            const int lane = threadIdx.x & 31;
            const int total_jobs = gated ? (token_count * 2) : token_count;
            for (int job = warp_idx0; job < total_jobs; job += warps_per_group)
            {
                const int row = gated ? (job >> 1) : job;
                const bool is_up = gated ? ((job & 1) != 0) : true;
                const int token_idx = (int) top_x[row];
                const rtc_half* in_row = hidden_state + (size_t) token_idx * hidden_dim;
                const rtc_half* suh = is_up ? exp_up_suh : exp_gate_suh;
                rtc_half* dst_h = (is_up ? temp_state_u : temp_state_g) + (size_t) row * hidden_dim;
                float local_amax = 0.0f;
                for (int ch = 0; ch < warps_per_token; ++ch)
                {
                    rtc_had_hf_r_128_inner<true, false>(
                        in_row + ch * 128,
                        dst_h + ch * 128,
                        suh + ch * 128,
                        0.088388347648f
                    );
                    rtc_half4 v = ((const rtc_half4*) (dst_h + ch * 128))[lane];
                    local_amax = rtc_fmaxf(local_amax, rtc_fmaxf(
                        rtc_fmaxf(rtc_fabsf(rtc_h2_lo_f(v.x)), rtc_fabsf(rtc_h2_hi_f(v.x))),
                        rtc_fmaxf(rtc_fabsf(rtc_h2_lo_f(v.y)), rtc_fabsf(rtc_h2_hi_f(v.y)))
                    ));
                }
                rtc_moe_pipe_i8::quantize_row_inplace_wave(dst_h, hidden_dim, local_amax, lane);
            }
#else
            const int total_warps = token_count * warps_per_token;
            for (int warp_idx = warp_idx0; warp_idx < total_warps; warp_idx += warps_per_group)
            {
                int token_idx = (int) top_x[warp_idx / warps_per_token];
                int token_off = warp_idx % warps_per_token;
                const rtc_half* in_ptr = hidden_state + (size_t) token_idx * hidden_dim + token_off * 128;
                if (gated)
                    rtc_had_hf_r_128_inner<true, false>(
                        in_ptr,
                        temp_state_g + 128 * warp_idx,
                        exp_gate_suh + 128 * token_off,
                        0.088388347648f
                    );
                rtc_had_hf_r_128_inner<true, false>(
                    in_ptr,
                    temp_state_u + 128 * warp_idx,
                    exp_up_suh + 128 * token_off,
                    0.088388347648f
                );
            }
#endif
            rtc_group_barrier(group_idx, group_size, barrier_counters_sense);
        }

        auto had_guad = [&]()
        {
            const int warps_per_token = intermediate_dim / 128;
#if RTC_ROCM && K_PIPE_I8
            const int lane = threadIdx.x & 31;
            for (int row = warp_idx0; row < token_count; row += warps_per_group)
            {
                rtc_half* row_g = temp_intermediate_g + (size_t) row * intermediate_dim;
                rtc_half* row_u = temp_intermediate_u + (size_t) row * intermediate_dim;
                float local_amax = 0.0f;
                for (int ch = 0; ch < warps_per_token; ++ch)
                {
                    rtc_had_hf_r_128_guad_inner(
                        row_g + ch * 128,
                        row_u + ch * 128,
                        row_g + ch * 128,
                        exp_gate_svh + ch * 128,
                        exp_up_svh + ch * 128,
                        exp_down_suh + ch * 128,
                        0.088388347648f,
                        act_limit,
                        act_limit2,
                        act_function
                    );
                    rtc_half4 v = ((const rtc_half4*) (row_g + ch * 128))[lane];
                    local_amax = rtc_fmaxf(local_amax, rtc_fmaxf(
                        rtc_fmaxf(rtc_fabsf(rtc_h2_lo_f(v.x)), rtc_fabsf(rtc_h2_hi_f(v.x))),
                        rtc_fmaxf(rtc_fabsf(rtc_h2_lo_f(v.y)), rtc_fabsf(rtc_h2_hi_f(v.y)))
                    ));
                }
                rtc_moe_pipe_i8::quantize_row_inplace_wave(row_g, intermediate_dim, local_amax, lane);
            }
#else
            const int total_warps = token_count * warps_per_token;
            for (int warp_idx = warp_idx0; warp_idx < total_warps; warp_idx += warps_per_group)
            {
                int token_off = warp_idx % warps_per_token;
                rtc_had_hf_r_128_guad_inner(
                    temp_intermediate_g + 128 * warp_idx,
                    temp_intermediate_u + 128 * warp_idx,
                    temp_intermediate_g + 128 * warp_idx,
                    exp_gate_svh + 128 * token_off,
                    exp_up_svh + 128 * token_off,
                    exp_down_suh + 128 * token_off,
                    0.088388347648f,
                    act_limit,
                    act_limit2,
                    act_function
                );
            }
#endif
            rtc_group_barrier(group_idx, group_size, barrier_counters_sense);
        };

#if RTC_ROCM
        constexpr bool uniform_k = (K_GATE == K_UP && K_UP == K_DOWN &&
                                    K_HALF_G == K_HALF_U && K_HALF_U == K_HALF_D);
        if constexpr (uniform_k)
        {
            // Keep one call site on RDNA so clang does not outline the GEMM body
            #pragma nounroll
            for (int p = gated ? 0 : 1; p < 3; ++p)
            {
                if (p == 2)
                {
                    rtc_group_barrier(group_idx, group_size, barrier_counters_sense);
                    had_guad();
                }
                const rtc_half* in_addr = p == 0 ? temp_state_g : (p == 1 ? temp_state_u : temp_intermediate_g);
                rtc_half* out_addr      = p == 0 ? temp_intermediate_g : (p == 1 ? temp_intermediate_u : temp_state_g);
                const u16* trellis      = p == 0 ? exp_gate_trellis : (p == 1 ? exp_up_trellis : exp_down_trellis);
                const int size_k        = p == 2 ? intermediate_dim : hidden_dim;
                const int size_n        = p == 2 ? hidden_dim : intermediate_dim;
#if K_PIPE_I8
                moe_gemm_rows_pipe_i8_rtc<K_GATE, (K_HALF_G != 0), K_NTILE>(in_addr, trellis, out_addr, token_count, size_k, size_n, locks);
#elif K_PIPE
                moe_gemm_rows_pipe_rtc<K_GATE, (K_HALF_G != 0), K_CB, K_NTILE>(in_addr, trellis, out_addr, token_count, size_k, size_n, locks);
#else
                moe_gemm_rows_rtc<K_GATE, (K_HALF_G != 0), K_CB, K_MTILE, K_NTILE>(in_addr, out_addr, trellis, token_count, size_k, size_n, locks);
#endif
            }
        }
        else
        {
#if K_PIPE_I8
            if (gated) moe_gemm_rows_pipe_i8_rtc<K_GATE, (K_HALF_G != 0), K_NTILE>(temp_state_g, exp_gate_trellis, temp_intermediate_g, token_count, hidden_dim, intermediate_dim, locks);
            moe_gemm_rows_pipe_i8_rtc<K_UP, (K_HALF_U != 0), K_NTILE>(temp_state_u, exp_up_trellis, temp_intermediate_u, token_count, hidden_dim, intermediate_dim, locks);
            rtc_group_barrier(group_idx, group_size, barrier_counters_sense);
            had_guad();
            moe_gemm_rows_pipe_i8_rtc<K_DOWN, (K_HALF_D != 0), K_NTILE>(temp_intermediate_g, exp_down_trellis, temp_state_g, token_count, intermediate_dim, hidden_dim, locks);
#elif K_PIPE
            if (gated) moe_gemm_rows_pipe_rtc<K_GATE, (K_HALF_G != 0), K_CB, K_NTILE>(temp_state_g, exp_gate_trellis, temp_intermediate_g, token_count, hidden_dim, intermediate_dim, locks);
            moe_gemm_rows_pipe_rtc<K_UP, (K_HALF_U != 0), K_CB, K_NTILE>(temp_state_u, exp_up_trellis, temp_intermediate_u, token_count, hidden_dim, intermediate_dim, locks);
            rtc_group_barrier(group_idx, group_size, barrier_counters_sense);
            had_guad();
            moe_gemm_rows_pipe_rtc<K_DOWN, (K_HALF_D != 0), K_CB, K_NTILE>(temp_intermediate_g, exp_down_trellis, temp_state_g, token_count, intermediate_dim, hidden_dim, locks);
#else
            if (gated) moe_gemm_rows_rtc<K_GATE, (K_HALF_G != 0), K_CB, K_MTILE, K_NTILE>(temp_state_g, temp_intermediate_g, exp_gate_trellis, token_count, hidden_dim, intermediate_dim, locks);
            moe_gemm_rows_rtc<K_UP, (K_HALF_U != 0), K_CB, K_MTILE, K_NTILE>(temp_state_u, temp_intermediate_u, exp_up_trellis, token_count, hidden_dim, intermediate_dim, locks);
            rtc_group_barrier(group_idx, group_size, barrier_counters_sense);
            had_guad();
            moe_gemm_rows_rtc<K_DOWN, (K_HALF_D != 0), K_CB, K_MTILE, K_NTILE>(temp_intermediate_g, temp_state_g, exp_down_trellis, token_count, intermediate_dim, hidden_dim, locks);
#endif
        }
#else
        if (gated)
            moe_gemm_rows_rtc<K_GATE, (K_HALF_G != 0), K_CB, K_MTILE, K_NTILE>(
                temp_state_g, temp_intermediate_g, exp_gate_trellis, token_count, hidden_dim, intermediate_dim, locks);
        moe_gemm_rows_rtc<K_UP, (K_HALF_U != 0), K_CB, K_MTILE, K_NTILE>(
            temp_state_u, temp_intermediate_u, exp_up_trellis, token_count, hidden_dim, intermediate_dim, locks);
        rtc_group_barrier(group_idx, group_size, barrier_counters_sense);
        had_guad();
        moe_gemm_rows_rtc<K_DOWN, (K_HALF_D != 0), K_CB, K_MTILE, K_NTILE>(
            temp_intermediate_g, temp_state_g, exp_down_trellis, token_count, intermediate_dim, hidden_dim, locks);
#endif
        rtc_group_barrier(group_idx, group_size, barrier_counters_sense);

        // Output Hadamard for down + scatter add (or deterministic slot store)
        {
            const int warps_per_token = hidden_dim / 128;
            const int total_warps = token_count * warps_per_token;
            const i64* top_x = token_sorted + start;
            const rtc_half* weights = weight_sorted + start;
            const i64 slot_base = output_scratch ? fused_base[expert_idx] : 0;
            for (int warp_idx = warp_idx0; warp_idx < total_warps; warp_idx += warps_per_group)
            {
                int row = warp_idx / warps_per_token;
                int token_idx = (int) top_x[row];
                float w = rtc_h_to_f(weights[row]);
                int token_off = warp_idx % warps_per_token;
                if (output_scratch)
                {
                    float* out_ptr = output_scratch + (slot_base + row) * hidden_dim + token_off * 128;
                    rtc_had_hf_r_128_d_inner<false>(
                        temp_state_g + 128 * warp_idx,
                        out_ptr,
                        exp_down_svh + 128 * token_off,
                        0.088388347648f * w,
                        sh_scatter
                    );
                }
                else
                {
                    float* out_ptr = output_state + (size_t) token_idx * hidden_dim + token_off * 128;
                    rtc_had_hf_r_128_d_inner<true>(
                        temp_state_g + 128 * warp_idx,
                        out_ptr,
                        exp_down_svh + 128 * token_off,
                        0.088388347648f * w,
                        sh_scatter
                    );
                }
            }
        }

        if (block_idx == 0 && threadIdx.x == 0)
            sched[2 + group_idx] = num_groups + rtc_atomic_add_i32(&sched[0], 1);
        rtc_group_barrier(group_idx, group_size, barrier_counters_sense);
        ticket = sched[2 + group_idx];
        if (!order) ++expert_idx;
    }

    if (block_idx == 0 && threadIdx.x == 0)
    {
        int retired = rtc_atomic_add_acq_rel_i32(&sched[1], 1);
        if (retired == num_groups - 1)
        {
            rtc_st_relaxed_i32(&sched[0], 0);
            rtc_st_relaxed_i32(&sched[1], 0);
        }
    }
}

#elif KERNEL_KIND == 1

extern "C" __global__ void exl3_moe_gather_rtc
(
    float* __restrict__ output_state,
    const float* __restrict__ output_scratch,
    const i64* __restrict__ flat_expert,
    const i64* __restrict__ inv_order,
    const i64* __restrict__ expert_start,
    const i64* __restrict__ slot_base,
    const i64* __restrict__ slot_kind,
    const rtc_half* __restrict__ weight_sorted,
    const int hidden_dim,
    const int topk,
    const int num_experts
)
{
    __shared__ i64 slots[RTC_MOE_GATHER_MAX_TOPK];
    __shared__ float wts[RTC_MOE_GATHER_MAX_TOPK];
    __shared__ int nslots;
    const int token = blockIdx.x;
    if (threadIdx.x < topk)
    {
        i64 a = (i64) token * topk + threadIdx.x;
        i64 e = flat_expert[a];
        i64 slot = -1;
        float wt = 1.0f;
        if (e >= 0 && e < num_experts)
        {
            i64 kind = slot_kind[e];
            if (kind)
            {
                i64 pos = inv_order[a];
                slot = slot_base[e] + (pos - expert_start[e]);
                if (kind == 2) wt = rtc_h_to_f(weight_sorted[pos]);
            }
        }
        slots[threadIdx.x] = slot;
        wts[threadIdx.x] = wt;
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        int n = 0;
        for (int k = 0; k < topk; ++k)
            if (slots[k] >= 0) { slots[n] = slots[k]; wts[n] = wts[k]; ++n; }
        nslots = n;
    }
    __syncthreads();
    const int n = nslots;
    if (n == 0) return;
    if constexpr (K_VEC != 0)
    {
        const int dim4 = hidden_dim / 4;
        const float4* scratch4 = (const float4*) output_scratch;
        float4* out4 = (float4*) (output_state + (i64) token * hidden_dim);
        for (int v = threadIdx.x; v < dim4; v += blockDim.x)
        {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int k = 0; k < n; ++k)
            {
                float4 x = scratch4[slots[k] * dim4 + v];
                float w = wts[k];
                s0 += x.x * w;
                s1 += x.y * w;
                s2 += x.z * w;
                s3 += x.w * w;
            }
            float4 cur = out4[v];
            cur.x += s0; cur.y += s1; cur.z += s2; cur.w += s3;
            out4[v] = cur;
        }
    }
    else
    {
        for (int col = threadIdx.x; col < hidden_dim; col += blockDim.x)
        {
            float sum = 0.0f;
            for (int k = 0; k < n; ++k)
                sum += output_scratch[slots[k] * hidden_dim + col] * wts[k];
            output_state[(i64) token * hidden_dim + col] += sum;
        }
    }
}

#elif KERNEL_KIND == 2

extern "C" __global__ __launch_bounds__(RTC_MOE_ROWS_THREADS)
void exl3_moe_rows_rtc
(
    const rtc_half* __restrict__ x,
    const i64* __restrict__ token_sorted,
    const i64* __restrict__ seg_start,
    const i64* __restrict__ seg_count,
    rtc_half* __restrict__ out,
    const int segs,
    const int dim
)
{
    __shared__ i64 src_row;
    if (threadIdx.x == 0)
    {
        i64 r = blockIdx.x;
        int b = 0;
        for (; b < segs - 1 && r >= seg_count[b]; ++b) r -= seg_count[b];
        src_row = token_sorted[seg_start[b] + r];
    }
    __syncthreads();
    const rtc_half* s = x + src_row * dim;
    rtc_half* o = out + (i64) blockIdx.x * dim;
    if constexpr (K_VEC != 0)
    {
        const uint4* s4 = (const uint4*) s;
        uint4* o4 = (uint4*) o;
        for (int v = threadIdx.x; v < dim / 8; v += RTC_MOE_ROWS_THREADS) o4[v] = s4[v];
    }
    else
        for (int d = threadIdx.x; d < dim; d += RTC_MOE_ROWS_THREADS) o[d] = s[d];
}

#elif KERNEL_KIND == 3

extern "C" __global__ __launch_bounds__(RTC_MOE_ROWS_THREADS)
void exl3_moe_rows_padded_rtc
(
    const rtc_half* __restrict__ x,
    const i64* __restrict__ token_sorted,
    const i64* __restrict__ seg_start,
    const i64* __restrict__ seg_count,
    rtc_half* __restrict__ out,
    const int cmax,
    const int dim
)
{
    const int b = blockIdx.x / cmax;
    const int r = blockIdx.x - b * cmax;
    rtc_half* o = out + (i64) blockIdx.x * dim;
    if (r < seg_count[b])
    {
        const i64 src_row = token_sorted[seg_start[b] + r];
        const rtc_half* s = x + src_row * dim;
        if constexpr (K_VEC != 0)
        {
            const uint4* s4 = (const uint4*) s;
            uint4* o4 = (uint4*) o;
            for (int v = threadIdx.x; v < dim / 8; v += RTC_MOE_ROWS_THREADS) o4[v] = s4[v];
        }
        else
            for (int d = threadIdx.x; d < dim; d += RTC_MOE_ROWS_THREADS) o[d] = s[d];
    }
    else
    {
        if constexpr (K_VEC != 0)
        {
            uint4* o4 = (uint4*) o;
            const uint4 z = uint4{0u, 0u, 0u, 0u};
            for (int v = threadIdx.x; v < dim / 8; v += RTC_MOE_ROWS_THREADS) o4[v] = z;
        }
        else
            for (int d = threadIdx.x; d < dim; d += RTC_MOE_ROWS_THREADS) o[d] = rtc_h_from_u16(0u);
    }
}

#endif
