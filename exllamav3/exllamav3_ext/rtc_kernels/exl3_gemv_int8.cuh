// Runtime-compiled (NVRTC & hipRTC) fused int8-activation GEMV for mul1 (cb 2) EXL3 tensors.
// Zero system headers: compiles directly via exllamav3.util.rtc.
//
// Required compile-time defines (-D):
//   BITS        : 1..8 (integer) or 1..3 (when HALF == 1)
//   C_FP32      : 0 (fp16 C) or 1 (fp32 C)
//   RESIDUAL    : 0 (plain int8) or 1 (int8 + error-feedback residual pass)
//   HALF        : 0 (integer bitrate) or 1 (half-integer bitrate BITS + 0.5)
//   IS_COOP     : 0 (compile exl3_gemv_int8_sq_rtc, requires M_ROWS = 1 or 2)
//                 1 (compile exl3_gemv_int8_coop_rtc)
//   M_ROWS      : 1 or 2 (required when IS_COOP == 0)

#include "rtc_compat.cuh"

#define NUM_THREADS           256
#define GEMV_STAGE_D          4
#define GEMV_STAGE_MAX_BYTES  (8 * GEMV_STAGE_D * 16 * 8 * 4)

// Per-slice-scale ("sq") + cooperative workspace layout (must match quant/exl3_gemv_int8.cpp):
//   [0 .. 4095]            : sq per-256-column completion counters
//   [4096 .. 5119]         : sq per-slice-per-row {q_s, s1_s, s2_s, pad}
//   [5120 .. 5123]         : coop sense-reversing grid barrier (untouched by sq)
//   [5124 ..]              : sq partials OR coop [2*size_n accs][4*size_m qsums][grid partial_max]
#define SQ_KSPLIT_CAP         64
#define SQ_MINROWS            16
#define SQ_ROWS_MAX           512
#define SQ_COUNTERS_CAP       4096
#define COOP_BARRIER_OFFSET   (SQ_COUNTERS_CAP + 4 * SQ_KSPLIT_CAP * 4)
#define SQ_WS_RESERVED        (COOP_BARRIER_OFFSET + 4)

namespace exl3_gemv_int8_rtc_ns {

RTC_INLINE void extract8_4bits_words(u32 a, u32 b,
    u32& w0, u32& w1, u32& w2, u32& w3,
    u32& w4, u32& w5, u32& w6, u32& w7)
{
    u32 s;
    RTC_FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffffu;
    RTC_BFE16_IMM(w6, b, 4);
    RTC_BFE16_IMM(w5, b, 8);
    RTC_BFE16_IMM(w4, b, 12);
    RTC_BFE16_IMM(w3, b, 16);
    w2 = s & 0xffffu;
    RTC_BFE16_IMM(w1, s, 4);
    RTC_BFE16_IMM(w0, s, 8);
}

template <int SHIFT>
RTC_INLINE void ext8_k1_imm_words(u32 a, u32 b,
    u32& w0, u32& w1, u32& w2, u32& w3,
    u32& w4, u32& w5, u32& w6, u32& w7)
{
    u32 v;
    if constexpr (SHIFT == 0) v = b;
    else v = rtc_funnelshift_r(b, a, SHIFT);
    w7 = v & 0xffffu;
    RTC_BFE16_IMM(w6, v, 1);
    RTC_BFE16_IMM(w5, v, 2);
    RTC_BFE16_IMM(w4, v, 3);
    RTC_BFE16_IMM(w3, v, 4);
    RTC_BFE16_IMM(w2, v, 5);
    RTC_BFE16_IMM(w1, v, 6);
    RTC_BFE16_IMM(w0, v, 7);
}

template <int SHIFT16>
RTC_INLINE void ext8_k2_imm_words(u32 a, u32 b,
    u32& w0, u32& w1, u32& w2, u32& w3,
    u32& w4, u32& w5, u32& w6, u32& w7)
{
    u32 v;
    if constexpr (SHIFT16) RTC_FSHF_IMM(v, b, a, 16);
    else v = b;
    w7 = v & 0xffffu;
    RTC_BFE16_IMM(w6, v, 2);
    RTC_BFE16_IMM(w5, v, 4);
    RTC_BFE16_IMM(w4, v, 6);
    RTC_BFE16_IMM(w3, v, 8);
    RTC_BFE16_IMM(w2, v, 10);
    RTC_BFE16_IMM(w1, v, 12);
    RTC_BFE16_IMM(w0, v, 14);
}

template <int S2>
RTC_INLINE void ext8_k3_imm_words(u32 a, u32 b,
    u32& w0, u32& w1, u32& w2, u32& w3,
    u32& w4, u32& w5, u32& w6, u32& w7)
{
    u32 t_hi, t_lo;
    if constexpr (S2 == 0) t_hi = b;
    else t_hi = rtc_funnelshift_r(b, a, S2);
    if constexpr (S2 + 12 >= 32) t_lo = a >> (S2 + 12 - 32);
    else t_lo = rtc_funnelshift_r(b, a, S2 + 12);
    w7 = t_hi & 0xffffu;
    RTC_BFE16_IMM(w6, t_hi, 3);
    RTC_BFE16_IMM(w5, t_hi, 6);
    RTC_BFE16_IMM(w4, t_hi, 9);
    w3 = t_lo & 0xffffu;
    RTC_BFE16_IMM(w2, t_lo, 3);
    RTC_BFE16_IMM(w1, t_lo, 6);
    RTC_BFE16_IMM(w0, t_lo, 9);
}

template <int bits, bool HALF_K>
RTC_INLINE constexpr int twords() { return HALF_K ? 4 * (2 * bits + 1) : 8 * bits; }

RTC_INLINE constexpr bool stage_smem(int bits, bool half_k = false)
{
    return half_k || bits == 5 || bits == 7;
}

RTC_INLINE constexpr int stage_bytes(int bits, bool half_k = false)
{
    return stage_smem(bits, half_k) ? 8 * GEMV_STAGE_D * (half_k ? 8 * (2 * bits + 1) : 16 * bits) * 4 : 0;
}

RTC_INLINE constexpr int sq_rows_max(int M, bool residual)
{
    int cap = (80 * 1024) / (32 + 64 * M * (residual ? 2 : 1));
    cap &= ~7;
    return cap < SQ_ROWS_MAX ? cap : SQ_ROWS_MAX;
}

template <bool residual>
RTC_INLINE void stage_splats
(
    const rtc_half* __restrict__ A_had_row,
    float q,
    u32* __restrict__ sh_as,
    u32* __restrict__ sh_as2,
    int kb0,
    int nrows
)
{
    __syncthreads();
    float rq = 1.0f / q;
    float rq2 = rq * 254.0f;
    for (int i = threadIdx.x; i < nrows * 16; i += NUM_THREADS)
    {
        float a = rtc_h_to_f(A_had_row[(kb0 << 4) + i]);
        int v = rtc_float2int_rn(a * rq);
        v = RTC_MAX(-127, RTC_MIN(127, v));
        sh_as[i] = ((u32)(u8)(i8) v) * 0x01010101u;
        if constexpr (residual)
        {
            float r = a - q * (float) v;
            int v2 = rtc_float2int_rn(r * rq2);
            v2 = RTC_MAX(-127, RTC_MIN(127, v2));
            sh_as2[i] = ((u32)(u8)(i8) v2) * 0x01010101u;
        }
    }
    __syncthreads();
}

template <bool residual>
RTC_INLINE void row_sums
(
    const rtc_half* __restrict__ Ar,
    float q,
    int size_k,
    float* __restrict__ qsums_row
)
{
    __shared__ int sh_s1[32];
    __shared__ int sh_s2[32];
    int t = threadIdx.x;
    float rq = 1.0f / q;
    float rq2 = rq * 254.0f;
    int s1 = 0, s2 = 0;
    for (int i = t; i < size_k; i += NUM_THREADS)
    {
        float a = rtc_h_to_f(Ar[i]);
        int v = rtc_float2int_rn(a * rq);
        v = RTC_MAX(-127, RTC_MIN(127, v));
        s1 += v;
        if constexpr (residual)
        {
            float r = a - q * (float) v;
            int v2 = rtc_float2int_rn(r * rq2);
            s2 += RTC_MAX(-127, RTC_MIN(127, v2));
        }
    }
    RTC_UNROLL
    for (int o = 16; o > 0; o >>= 1)
    {
        s1 += rtc_shfl_xor(s1, o);
        s2 += rtc_shfl_xor(s2, o);
    }
    if ((t & 31) == 0) { sh_s1[t >> 5] = s1; sh_s2[t >> 5] = s2; }
    __syncthreads();
    if (t < 32)
    {
        int v1 = t < (NUM_THREADS >> 5) ? sh_s1[t] : 0;
        int v2 = t < (NUM_THREADS >> 5) ? sh_s2[t] : 0;
        RTC_UNROLL
        for (int o = 16; o > 0; o >>= 1)
        {
            v1 += rtc_shfl_xor(v1, o);
            v2 += rtc_shfl_xor(v2, o);
        }
        if (t == 0)
        {
            qsums_row[0] = q;
            ((int*) qsums_row)[1] = v1;
            ((int*) qsums_row)[2] = v2;
        }
    }
    __syncthreads();
}

template <int M, bool residual, bool atomic = true>
RTC_INLINE void unit_wide
(
    const u16* __restrict__ B,
    int* __restrict__ accs,
    size_t acc_stride,
    const u32* __restrict__ sh_as,
    int slice_stride,
    int nb256,
    int kb0,
    int nrows,
    int size_n
)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nbp = nb256 * 8 + warp;
    const int row_stride = size_n * 2;
    const u32* bp = ((const u32*) B) + (size_t) kb0 * row_stride + (size_t) nbp * 64 + 2 * lane;
    int c2 = (lane & 1) ? 4 : 0;
    int shfl_src = (lane & 16) | ((lane + 15) & 15);

    int iacc0[M] = {}, iacc1[M] = {}, jacc0[M] = {}, jacc1[M] = {};
    uint2 r0 = *(const uint2*) bp;
    uint2 r1 = {};
    if (nrows > 1) r1 = *(const uint2*) (bp + row_stride);

    for (int kb = 0; kb < nrows; ++kb)
    {
        uint2 r2 = {};
        if (kb + 2 < nrows) r2 = *(const uint2*) (bp + (size_t) (kb + 2) * row_stride);
        u32 prev = rtc_shfl(r0.y, shfl_src);

        u32 w0, w1, w2, w3, w4, w5, w6, w7;
        u32 v0, v1, v2, v3, v4, v5, v6, v7;
        extract8_4bits_words(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
        extract8_4bits_words(r0.x, r0.y, v0, v1, v2, v3, v4, v5, v6, v7);
        w0 *= 0x83DCD12Du; w1 *= 0x83DCD12Du; w2 *= 0x83DCD12Du; w3 *= 0x83DCD12Du;
        w4 *= 0x83DCD12Du; w5 *= 0x83DCD12Du; w6 *= 0x83DCD12Du; w7 *= 0x83DCD12Du;
        v0 *= 0x83DCD12Du; v1 *= 0x83DCD12Du; v2 *= 0x83DCD12Du; v3 *= 0x83DCD12Du;
        v4 *= 0x83DCD12Du; v5 *= 0x83DCD12Du; v6 *= 0x83DCD12Du; v7 *= 0x83DCD12Du;

        RTC_UNROLL
        for (int r = 0; r < M; ++r)
        {
            const u32* as = sh_as + r * slice_stride + (kb << 4);
            uint4 as0 = *(const uint4*) (as + c2);
            uint4 as8 = *(const uint4*) (as + c2 + 8);
            iacc0[r] = rtc_dp4a_us(w0, as0.x, iacc0[r]);
            iacc0[r] = rtc_dp4a_us(w1, as0.y, iacc0[r]);
            iacc0[r] = rtc_dp4a_us(w2, as8.x, iacc0[r]);
            iacc0[r] = rtc_dp4a_us(w3, as8.y, iacc0[r]);
            iacc1[r] = rtc_dp4a_us(w4, as0.x, iacc1[r]);
            iacc1[r] = rtc_dp4a_us(w5, as0.y, iacc1[r]);
            iacc1[r] = rtc_dp4a_us(w6, as8.x, iacc1[r]);
            iacc1[r] = rtc_dp4a_us(w7, as8.y, iacc1[r]);
            iacc0[r] = rtc_dp4a_us(v0, as0.z, iacc0[r]);
            iacc0[r] = rtc_dp4a_us(v1, as0.w, iacc0[r]);
            iacc0[r] = rtc_dp4a_us(v2, as8.z, iacc0[r]);
            iacc0[r] = rtc_dp4a_us(v3, as8.w, iacc0[r]);
            iacc1[r] = rtc_dp4a_us(v4, as0.z, iacc1[r]);
            iacc1[r] = rtc_dp4a_us(v5, as0.w, iacc1[r]);
            iacc1[r] = rtc_dp4a_us(v6, as8.z, iacc1[r]);
            iacc1[r] = rtc_dp4a_us(v7, as8.w, iacc1[r]);
            if constexpr (residual)
            {
                const u32* as2 = sh_as + (M + r) * slice_stride + (kb << 4);
                uint4 bs0 = *(const uint4*) (as2 + c2);
                uint4 bs8 = *(const uint4*) (as2 + c2 + 8);
                jacc0[r] = rtc_dp4a_us(w0, bs0.x, jacc0[r]);
                jacc0[r] = rtc_dp4a_us(w1, bs0.y, jacc0[r]);
                jacc0[r] = rtc_dp4a_us(w2, bs8.x, jacc0[r]);
                jacc0[r] = rtc_dp4a_us(w3, bs8.y, jacc0[r]);
                jacc1[r] = rtc_dp4a_us(w4, bs0.x, jacc1[r]);
                jacc1[r] = rtc_dp4a_us(w5, bs0.y, jacc1[r]);
                jacc1[r] = rtc_dp4a_us(w6, bs8.x, jacc1[r]);
                jacc1[r] = rtc_dp4a_us(w7, bs8.y, jacc1[r]);
                jacc0[r] = rtc_dp4a_us(v0, bs0.z, jacc0[r]);
                jacc0[r] = rtc_dp4a_us(v1, bs0.w, jacc0[r]);
                jacc0[r] = rtc_dp4a_us(v2, bs8.z, jacc0[r]);
                jacc0[r] = rtc_dp4a_us(v3, bs8.w, jacc0[r]);
                jacc1[r] = rtc_dp4a_us(v4, bs0.z, jacc1[r]);
                jacc1[r] = rtc_dp4a_us(v5, bs0.w, jacc1[r]);
                jacc1[r] = rtc_dp4a_us(v6, bs8.z, jacc1[r]);
                jacc1[r] = rtc_dp4a_us(v7, bs8.w, jacc1[r]);
            }
        }

        r0 = r1;
        r1 = r2;
    }

    RTC_UNROLL
    for (int r = 0; r < M; ++r)
    {
        iacc0[r] += rtc_shfl_xor(iacc0[r], 1);
        iacc1[r] += rtc_shfl_xor(iacc1[r], 1);
        if constexpr (residual)
        {
            jacc0[r] += rtc_shfl_xor(jacc0[r], 1);
            jacc1[r] += rtc_shfl_xor(jacc1[r], 1);
        }
    }
    if (!(lane & 1))
    {
        int nb = nbp * 2 + (lane >> 4);
        int n0 = nb * 16 + ((lane & 15) >> 1);
        RTC_UNROLL
        for (int r = 0; r < M; ++r)
        {
            int* acc = accs + r * acc_stride;
            if constexpr (atomic)
            {
                rtc_atomic_add_i32(acc + n0, iacc0[r]);
                rtc_atomic_add_i32(acc + n0 + 8, iacc1[r]);
                if constexpr (residual)
                {
                    rtc_atomic_add_i32(acc + size_n + n0, jacc0[r]);
                    rtc_atomic_add_i32(acc + size_n + n0 + 8, jacc1[r]);
                }
            }
            else
            {
                acc[n0] = iacc0[r];
                acc[n0 + 8] = iacc1[r];
                if constexpr (residual)
                {
                    acc[size_n + n0] = jacc0[r];
                    acc[size_n + n0 + 8] = jacc1[r];
                }
            }
        }
    }
}

template <int bits, int M, bool residual, bool HALF_K = false>
RTC_INLINE void pair_row
(
    const u32* blockA, const u32* blockB,
    const u32* as_kb,
    int slice_stride, int c2, const RtcDqLaneMeta<bits, HALF_K>& dq_meta,
    int* ia0, int* ia1, int* ib0, int* ib1,
    int* ja0, int* ja1, int* jb0, int* jb1
)
{
    u32 w0, w1, w2, w3, w4, w5, w6, w7;
    rtc_dq_extract_w8_pre<bits, HALF_K>(blockA, dq_meta, w0, w1, w2, w3, w4, w5, w6, w7);
    w0 *= 0x83DCD12Du; w1 *= 0x83DCD12Du; w2 *= 0x83DCD12Du; w3 *= 0x83DCD12Du;
    w4 *= 0x83DCD12Du; w5 *= 0x83DCD12Du; w6 *= 0x83DCD12Du; w7 *= 0x83DCD12Du;
    RTC_UNROLL
    for (int r = 0; r < M; ++r)
    {
        const u32* as = as_kb + r * slice_stride;
        uint2 as01 = *(const uint2*) (as + c2);
        uint2 as89 = *(const uint2*) (as + c2 + 8);
        ia0[r] = rtc_dp4a_us(w0, as01.x, ia0[r]);
        ia0[r] = rtc_dp4a_us(w1, as01.y, ia0[r]);
        ia0[r] = rtc_dp4a_us(w2, as89.x, ia0[r]);
        ia0[r] = rtc_dp4a_us(w3, as89.y, ia0[r]);
        ia1[r] = rtc_dp4a_us(w4, as01.x, ia1[r]);
        ia1[r] = rtc_dp4a_us(w5, as01.y, ia1[r]);
        ia1[r] = rtc_dp4a_us(w6, as89.x, ia1[r]);
        ia1[r] = rtc_dp4a_us(w7, as89.y, ia1[r]);
        if constexpr (residual)
        {
            const u32* as2 = as_kb + (M + r) * slice_stride;
            uint2 bs01 = *(const uint2*) (as2 + c2);
            uint2 bs89 = *(const uint2*) (as2 + c2 + 8);
            ja0[r] = rtc_dp4a_us(w0, bs01.x, ja0[r]);
            ja0[r] = rtc_dp4a_us(w1, bs01.y, ja0[r]);
            ja0[r] = rtc_dp4a_us(w2, bs89.x, ja0[r]);
            ja0[r] = rtc_dp4a_us(w3, bs89.y, ja0[r]);
            ja1[r] = rtc_dp4a_us(w4, bs01.x, ja1[r]);
            ja1[r] = rtc_dp4a_us(w5, bs01.y, ja1[r]);
            ja1[r] = rtc_dp4a_us(w6, bs89.x, ja1[r]);
            ja1[r] = rtc_dp4a_us(w7, bs89.y, ja1[r]);
        }
    }

    rtc_dq_extract_w8_pre<bits, HALF_K>(blockB, dq_meta, w0, w1, w2, w3, w4, w5, w6, w7);
    w0 *= 0x83DCD12Du; w1 *= 0x83DCD12Du; w2 *= 0x83DCD12Du; w3 *= 0x83DCD12Du;
    w4 *= 0x83DCD12Du; w5 *= 0x83DCD12Du; w6 *= 0x83DCD12Du; w7 *= 0x83DCD12Du;
    RTC_UNROLL
    for (int r = 0; r < M; ++r)
    {
        const u32* as = as_kb + r * slice_stride;
        uint2 as01 = *(const uint2*) (as + c2);
        uint2 as89 = *(const uint2*) (as + c2 + 8);
        ib0[r] = rtc_dp4a_us(w0, as01.x, ib0[r]);
        ib0[r] = rtc_dp4a_us(w1, as01.y, ib0[r]);
        ib0[r] = rtc_dp4a_us(w2, as89.x, ib0[r]);
        ib0[r] = rtc_dp4a_us(w3, as89.y, ib0[r]);
        ib1[r] = rtc_dp4a_us(w4, as01.x, ib1[r]);
        ib1[r] = rtc_dp4a_us(w5, as01.y, ib1[r]);
        ib1[r] = rtc_dp4a_us(w6, as89.x, ib1[r]);
        ib1[r] = rtc_dp4a_us(w7, as89.y, ib1[r]);
        if constexpr (residual)
        {
            const u32* as2 = as_kb + (M + r) * slice_stride;
            uint2 bs01 = *(const uint2*) (as2 + c2);
            uint2 bs89 = *(const uint2*) (as2 + c2 + 8);
            jb0[r] = rtc_dp4a_us(w0, bs01.x, jb0[r]);
            jb0[r] = rtc_dp4a_us(w1, bs01.y, jb0[r]);
            jb0[r] = rtc_dp4a_us(w2, bs89.x, jb0[r]);
            jb0[r] = rtc_dp4a_us(w3, bs89.y, jb0[r]);
            jb1[r] = rtc_dp4a_us(w4, bs01.x, jb1[r]);
            jb1[r] = rtc_dp4a_us(w5, bs01.y, jb1[r]);
            jb1[r] = rtc_dp4a_us(w6, bs89.x, jb1[r]);
            jb1[r] = rtc_dp4a_us(w7, bs89.y, jb1[r]);
        }
    }
}

template <int M, bool residual, bool atomic = true>
RTC_INLINE void pair_tail
(
    int* __restrict__ accs, size_t acc_stride, int nbp, int lane, int size_n,
    int* ia0, int* ia1, int* ib0, int* ib1,
    int* ja0, int* ja1, int* jb0, int* jb1
)
{
    RTC_UNROLL
    for (int r = 0; r < M; ++r)
    {
        RTC_UNROLL
        for (int o = 1; o < 4; o <<= 1)
        {
            ia0[r] += rtc_shfl_xor(ia0[r], o);
            ia1[r] += rtc_shfl_xor(ia1[r], o);
            ib0[r] += rtc_shfl_xor(ib0[r], o);
            ib1[r] += rtc_shfl_xor(ib1[r], o);
            if constexpr (residual)
            {
                ja0[r] += rtc_shfl_xor(ja0[r], o);
                ja1[r] += rtc_shfl_xor(ja1[r], o);
                jb0[r] += rtc_shfl_xor(jb0[r], o);
                jb1[r] += rtc_shfl_xor(jb1[r], o);
            }
        }
    }
    if ((lane & 3) == 0)
    {
        int nA = (nbp * 2) * 16 + (lane >> 2);
        int nB = nA + 16;
        RTC_UNROLL
        for (int r = 0; r < M; ++r)
        {
            int* acc = accs + r * acc_stride;
            if constexpr (atomic)
            {
                rtc_atomic_add_i32(acc + nA, ia0[r]);
                rtc_atomic_add_i32(acc + nA + 8, ia1[r]);
                rtc_atomic_add_i32(acc + nB, ib0[r]);
                rtc_atomic_add_i32(acc + nB + 8, ib1[r]);
                if constexpr (residual)
                {
                    rtc_atomic_add_i32(acc + size_n + nA, ja0[r]);
                    rtc_atomic_add_i32(acc + size_n + nA + 8, ja1[r]);
                    rtc_atomic_add_i32(acc + size_n + nB, jb0[r]);
                    rtc_atomic_add_i32(acc + size_n + nB + 8, jb1[r]);
                }
            }
            else
            {
                acc[nA] = ia0[r];
                acc[nA + 8] = ia1[r];
                acc[nB] = ib0[r];
                acc[nB + 8] = ib1[r];
                if constexpr (residual)
                {
                    acc[size_n + nA] = ja0[r];
                    acc[size_n + nA + 8] = ja1[r];
                    acc[size_n + nB] = jb0[r];
                    acc[size_n + nB + 8] = jb1[r];
                }
            }
        }
    }
}

template <int bits, int M, bool residual, bool atomic = true, bool HALF_K = false>
RTC_INLINE void unit_narrow
(
    const u16* __restrict__ B,
    int* __restrict__ accs,
    size_t acc_stride,
    const u32* __restrict__ sh_as,
    int slice_stride,
    int nb256,
    int kb0,
    int nrows,
    int size_n
)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    constexpr int TWORDS = twords<bits, HALF_K>();
    int nbp = nb256 * 8 + warp;
    const int row_stride = size_n / 16 * TWORDS;
    const u32* bp = ((const u32*) B) + (size_t) kb0 * row_stride + (size_t) nbp * (2 * TWORDS);
    const RtcDqLaneMeta<bits, HALF_K> dq_meta(lane);
    int c2 = 2 * (lane & 3);
    int ia0[M] = {}, ia1[M] = {}, ib0[M] = {}, ib1[M] = {};
    int ja0[M] = {}, ja1[M] = {}, jb0[M] = {}, jb1[M] = {};

    for (int kb = 0; kb < nrows; ++kb)
    {
        const u32* blockA = bp + (size_t) kb * row_stride;
        pair_row<bits, M, residual, HALF_K>(blockA, blockA + TWORDS,
            sh_as + (kb << 4), slice_stride, c2, dq_meta,
            ia0, ia1, ib0, ib1, ja0, ja1, jb0, jb1);
    }
    pair_tail<M, residual, atomic>(accs, acc_stride, nbp, lane, size_n, ia0, ia1, ib0, ib1, ja0, ja1, jb0, jb1);
}

template <int bits, int M, bool residual, bool atomic = true, bool HALF_K = false>
RTC_INLINE void unit_smem
(
    const u16* __restrict__ B,
    int* __restrict__ accs,
    size_t acc_stride,
    const u32* __restrict__ sh_as,
    int slice_stride,
    u32* __restrict__ sh_b,
    int nb256,
    int kb0,
    int nrows,
    int size_n
)
{
    constexpr int D = GEMV_STAGE_D;
    constexpr int TWORDS = twords<bits, HALF_K>();
    constexpr int pairwords = 2 * TWORDS;
    constexpr int chunks = pairwords / 4;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nbp = nb256 * 8 + warp;
    const int row_stride = size_n / 16 * TWORDS;
    const u32* bp = ((const u32*) B) + (size_t) kb0 * row_stride + (size_t) nbp * pairwords;
    u32* sb = sh_b + warp * (D * pairwords);

    auto stage_row = [&] (int kb)
    {
        if (kb < nrows && lane < chunks)
            rtc_cp_async_16(sb + (kb % D) * pairwords + lane * 4, bp + (size_t) kb * row_stride + lane * 4);
        rtc_cp_async_commit();
    };
    RTC_UNROLL
    for (int r = 0; r < D - 1; ++r) stage_row(r);

    const RtcDqLaneMeta<bits, HALF_K> dq_meta(lane);
    int c2 = 2 * (lane & 3);
    int ia0[M] = {}, ia1[M] = {}, ib0[M] = {}, ib1[M] = {};
    int ja0[M] = {}, ja1[M] = {}, jb0[M] = {}, jb1[M] = {};

    for (int kb = 0; kb < nrows; ++kb)
    {
        rtc_cp_async_wait<D - 2>();
        rtc_syncwarp();
        stage_row(kb + D - 1);

        const u32* blockA = sb + (kb % D) * pairwords;
        pair_row<bits, M, residual, HALF_K>(blockA, blockA + TWORDS,
            sh_as + (kb << 4), slice_stride, c2, dq_meta,
            ia0, ia1, ib0, ib1, ja0, ja1, jb0, jb1);
    }
    pair_tail<M, residual, atomic>(accs, acc_stride, nbp, lane, size_n, ia0, ia1, ib0, ib1, ja0, ja1, jb0, jb1);
}

struct gemv_u32x3 { u32 x, y, z; };

template <int bits, int M, bool residual, bool atomic = true>
RTC_INLINE void unit_wide_4t
(
    const u16* __restrict__ B,
    int* __restrict__ accs,
    size_t acc_stride,
    const u32* __restrict__ sh_as,
    int slice_stride,
    int* __restrict__ sh_red,
    int nb256,
    int kb0,
    int nrows,
    int size_n
)
{
    static_assert(bits == 1 || bits == 2 || bits == 3, "unit_wide_4t supports K = 1, 2, 3");
    constexpr int TWORDS = 8 * bits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wn = warp & 3;
    const int wk = warp >> 2;

    const int mid = (nrows + 1) >> 1;
    const int kb_start = wk ? mid : 0;
    const int kb_end   = wk ? nrows : mid;
    const int n_iter   = kb_end - kb_start;

    const int row_stride = (size_n >> 4) * TWORDS;
    const u32* bp = ((const u32*) B)
                  + (size_t) (kb0 + kb_start) * row_stride
                  + (size_t) (nb256 * 16 + wn * 4) * TWORDS
                  + bits * lane;
    const int shfl_src = (lane & 24) | ((lane + 7) & 7);

    int iacc0[M] = {}, iacc1[M] = {}, jacc0[M] = {}, jacc1[M] = {};

    auto do_run = [&] (u32 w0, u32 w1, u32 w2, u32 w3,
                       u32 w4, u32 w5, u32 w6, u32 w7,
                       int kb, int run_r)
    {
        w0 *= 0x83DCD12Du; w1 *= 0x83DCD12Du; w2 *= 0x83DCD12Du; w3 *= 0x83DCD12Du;
        w4 *= 0x83DCD12Du; w5 *= 0x83DCD12Du; w6 *= 0x83DCD12Du; w7 *= 0x83DCD12Du;
        const int k2 = run_r << 1;
        RTC_UNROLL
        for (int r = 0; r < M; ++r)
        {
            const u32* as = sh_as + r * slice_stride + (kb << 4);
            uint2 as01 = *(const uint2*) (as + k2);
            uint2 as89 = *(const uint2*) (as + k2 + 8);
            iacc0[r] = rtc_dp4a_us(w0, as01.x, iacc0[r]);
            iacc0[r] = rtc_dp4a_us(w1, as01.y, iacc0[r]);
            iacc0[r] = rtc_dp4a_us(w2, as89.x, iacc0[r]);
            iacc0[r] = rtc_dp4a_us(w3, as89.y, iacc0[r]);
            iacc1[r] = rtc_dp4a_us(w4, as01.x, iacc1[r]);
            iacc1[r] = rtc_dp4a_us(w5, as01.y, iacc1[r]);
            iacc1[r] = rtc_dp4a_us(w6, as89.x, iacc1[r]);
            iacc1[r] = rtc_dp4a_us(w7, as89.y, iacc1[r]);
            if constexpr (residual)
            {
                const u32* as2 = sh_as + (M + r) * slice_stride + (kb << 4);
                uint2 bs01 = *(const uint2*) (as2 + k2);
                uint2 bs89 = *(const uint2*) (as2 + k2 + 8);
                jacc0[r] = rtc_dp4a_us(w0, bs01.x, jacc0[r]);
                jacc0[r] = rtc_dp4a_us(w1, bs01.y, jacc0[r]);
                jacc0[r] = rtc_dp4a_us(w2, bs89.x, jacc0[r]);
                jacc0[r] = rtc_dp4a_us(w3, bs89.y, jacc0[r]);
                jacc1[r] = rtc_dp4a_us(w4, bs01.x, jacc1[r]);
                jacc1[r] = rtc_dp4a_us(w5, bs01.y, jacc1[r]);
                jacc1[r] = rtc_dp4a_us(w6, bs89.x, jacc1[r]);
                jacc1[r] = rtc_dp4a_us(w7, bs89.y, jacc1[r]);
            }
        }
    };

    if (n_iter > 0)
    {
        if constexpr (bits == 1)
        {
            u32 r0 = *bp;
            u32 r1 = (n_iter > 1) ? *(bp + row_stride) : 0u;
            for (int i = 0; i < n_iter; ++i)
            {
                u32 r2 = (i + 2 < n_iter) ? *(bp + (size_t) (i + 2) * row_stride) : 0u;
                u32 prev = rtc_shfl(r0, shfl_src);
                u32 w0, w1, w2, w3, w4, w5, w6, w7;
                const int kb = kb_start + i;
                ext8_k1_imm_words<24>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7); do_run(w0, w1, w2, w3, w4, w5, w6, w7, kb, 0);
                ext8_k1_imm_words<16>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7); do_run(w0, w1, w2, w3, w4, w5, w6, w7, kb, 1);
                ext8_k1_imm_words<8> (prev, r0, w0, w1, w2, w3, w4, w5, w6, w7); do_run(w0, w1, w2, w3, w4, w5, w6, w7, kb, 2);
                ext8_k1_imm_words<0> (prev, r0, w0, w1, w2, w3, w4, w5, w6, w7); do_run(w0, w1, w2, w3, w4, w5, w6, w7, kb, 3);
                r0 = r1;
                r1 = r2;
            }
        }
        else if constexpr (bits == 2)
        {
            uint2 r0 = *(const uint2*) bp;
            uint2 r1 = (n_iter > 1) ? *(const uint2*) (bp + row_stride) : uint2{0u, 0u};
            for (int i = 0; i < n_iter; ++i)
            {
                uint2 r2 = (i + 2 < n_iter) ? *(const uint2*) (bp + (size_t) (i + 2) * row_stride) : uint2{0u, 0u};
                u32 prev = rtc_shfl(r0.y, shfl_src);
                u32 w0, w1, w2, w3, w4, w5, w6, w7;
                const int kb = kb_start + i;
                ext8_k2_imm_words<1>(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7); do_run(w0, w1, w2, w3, w4, w5, w6, w7, kb, 0);
                ext8_k2_imm_words<0>(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7); do_run(w0, w1, w2, w3, w4, w5, w6, w7, kb, 1);
                ext8_k2_imm_words<1>(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7); do_run(w0, w1, w2, w3, w4, w5, w6, w7, kb, 2);
                ext8_k2_imm_words<0>(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7); do_run(w0, w1, w2, w3, w4, w5, w6, w7, kb, 3);
                r0 = r1;
                r1 = r2;
            }
        }
        else  // bits == 3
        {
            auto load3 = [] (const u32* p) -> gemv_u32x3 { return { p[0], p[1], p[2] }; };
            gemv_u32x3 r0 = load3(bp);
            gemv_u32x3 r1 = (n_iter > 1) ? load3(bp + row_stride) : gemv_u32x3{0u, 0u, 0u};
            for (int i = 0; i < n_iter; ++i)
            {
                gemv_u32x3 r2 = (i + 2 < n_iter) ? load3(bp + (size_t) (i + 2) * row_stride) : gemv_u32x3{0u, 0u, 0u};
                u32 prev = rtc_shfl(r0.z, shfl_src);
                u32 w0, w1, w2, w3, w4, w5, w6, w7;
                const int kb = kb_start + i;
                ext8_k3_imm_words<8> (prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7); do_run(w0, w1, w2, w3, w4, w5, w6, w7, kb, 0);
                ext8_k3_imm_words<16>(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7); do_run(w0, w1, w2, w3, w4, w5, w6, w7, kb, 1);
                ext8_k3_imm_words<24>(r0.y, r0.z, w0, w1, w2, w3, w4, w5, w6, w7); do_run(w0, w1, w2, w3, w4, w5, w6, w7, kb, 2);
                ext8_k3_imm_words<0> (r0.y, r0.z, w0, w1, w2, w3, w4, w5, w6, w7); do_run(w0, w1, w2, w3, w4, w5, w6, w7, kb, 3);
                r0 = r1;
                r1 = r2;
            }
        }
    }

    const int lcol0 = wn * 64 + (lane >> 3) * 16 + (lane & 7);
    const int n0 = nb256 * 256 + lcol0;

    if constexpr (atomic)
    {
        if (n_iter > 0)
        {
            RTC_UNROLL
            for (int r = 0; r < M; ++r)
            {
                int* acc = accs + r * acc_stride;
                rtc_atomic_add_i32(acc + n0, iacc0[r]);
                rtc_atomic_add_i32(acc + n0 + 8, iacc1[r]);
                if constexpr (residual)
                {
                    rtc_atomic_add_i32(acc + size_n + n0, jacc0[r]);
                    rtc_atomic_add_i32(acc + size_n + n0 + 8, jacc1[r]);
                }
            }
        }
    }
    else
    {
        if (wk == 1)
        {
            RTC_UNROLL
            for (int r = 0; r < M; ++r)
            {
                sh_red[r * 256 + lcol0]     = iacc0[r];
                sh_red[r * 256 + lcol0 + 8] = iacc1[r];
            }
        }
        __syncthreads();
        if (wk == 0)
        {
            RTC_UNROLL
            for (int r = 0; r < M; ++r)
            {
                int* acc = accs + r * acc_stride;
                acc[n0]     = iacc0[r] + sh_red[r * 256 + lcol0];
                acc[n0 + 8] = iacc1[r] + sh_red[r * 256 + lcol0 + 8];
            }
        }
        if constexpr (residual)
        {
            __syncthreads();
            if (wk == 1)
            {
                RTC_UNROLL
                for (int r = 0; r < M; ++r)
                {
                    sh_red[r * 256 + lcol0]     = jacc0[r];
                    sh_red[r * 256 + lcol0 + 8] = jacc1[r];
                }
            }
            __syncthreads();
            if (wk == 0)
            {
                RTC_UNROLL
                for (int r = 0; r < M; ++r)
                {
                    int* acc = accs + r * acc_stride;
                    acc[size_n + n0]     = jacc0[r] + sh_red[r * 256 + lcol0];
                    acc[size_n + n0 + 8] = jacc1[r] + sh_red[r * 256 + lcol0 + 8];
                }
            }
        }
    }
}

template <bool c_fp32, bool residual>
RTC_INLINE void epilogue
(
    int* __restrict__ accs,
    void* __restrict__ C_row,
    const float* __restrict__ qrow,
    const rtc_half* __restrict__ svh,
    float* __restrict__ sh_tmp,
    int size_n,
    float output_scale
)
{
    int lane = threadIdx.x & 31;
    int warps_grid = gridDim.x * NUM_THREADS / 32;
    int this_warp = threadIdx.x / 32 + NUM_THREADS / 32 * blockIdx.x;
    float* tmp = sh_tmp + (threadIdx.x / 32) * 128;

    float k_inv  = rtc_h_to_f(rtc_h_from_u16(0x1eeeu));
    float k_bias = rtc_h_to_f(rtc_h_from_u16(0xc931u));
    float q = qrow[0];
    float q2 = q * (1.0f / 254.0f);
    float suma = q * (float) ((const int*) qrow)[1];
    if constexpr (residual) suma += q2 * (float) ((const int*) qrow)[2];
    float corr = (1024.0f * k_inv + k_bias) * suma;

    int total_chunks = size_n / 128;
    for (; this_warp < total_chunks; this_warp += warps_grid)
    {
        int base = this_warp * 128;
        RTC_UNROLL
        for (int i = 0; i < 4; ++i)
        {
            int j = lane * 4 + i;
            float s = q * (float) accs[base + j];
            accs[base + j] = 0;
            if constexpr (residual)
            {
                s += q2 * (float) accs[size_n + base + j];
                accs[size_n + base + j] = 0;
            }
            tmp[j] = k_inv * s + corr;
        }
        rtc_syncwarp();
        if constexpr (c_fp32)
            rtc_had_ff_r_128_inner<false, true>(tmp, ((float*) C_row) + base, svh + base, 0.088388347648f * output_scale);
        else
            rtc_had_fh_r_128_inner<false, true>(tmp, ((rtc_half*) C_row) + base, svh + base, 0.088388347648f * output_scale);
        rtc_syncwarp();
    }
}

template <int M, bool residual>
RTC_INLINE void stage_slice
(
    const rtc_half* __restrict__ A,
    int size_m,
    int size_k,
    const rtc_half* __restrict__ suh,
    float* __restrict__ qs,
    rtc_half* __restrict__ sh_ah,
    u32* __restrict__ sh_as,
    int slice_stride,
    float* __restrict__ sh_red,
    int kb0,
    int nrows
)
{
    int t = threadIdx.x;
    int nel = nrows * 16;
    RTC_UNROLL
    for (int r = 0; r < M; ++r)
    {
        u32* as = sh_as + r * slice_stride;
        u32* as2 = sh_as + (M + r) * slice_stride;
        float* qsr = qs + 4 * r;
        __syncthreads();
        if (r >= size_m)
        {
            for (int i = t; i < nel; i += NUM_THREADS)
            {
                as[i] = 0;
                if constexpr (residual) as2[i] = 0;
            }
            if (t == 0)
            {
                qsr[0] = 1.0f;
                ((int*) qsr)[1] = 0;
                ((int*) qsr)[2] = 0;
            }
            continue;
        }
        const rtc_half* Ar = A + (size_t) r * size_k;
        for (int sp = t >> 5; sp < (nel >> 7); sp += NUM_THREADS >> 5)
            rtc_had_hf_r_128_inner<true, false>(Ar + (kb0 << 4) + (sp << 7), sh_ah + (sp << 7), suh + (kb0 << 4) + (sp << 7), 0.088388347648f);
        __syncthreads();

        float mx = 0.0f;
        for (int i = t; i < nel; i += NUM_THREADS) mx = rtc_fmaxf(mx, rtc_fabsf(rtc_h_to_f(sh_ah[i])));
        RTC_UNROLL
        for (int o = 16; o > 0; o >>= 1) mx = rtc_fmaxf(mx, rtc_shfl_xor(mx, o));
        if ((t & 31) == 0) sh_red[t >> 5] = mx;
        __syncthreads();
        if (t < 32)
        {
            float v = t < (NUM_THREADS >> 5) ? sh_red[t] : 0.0f;
            RTC_UNROLL
            for (int o = 16; o > 0; o >>= 1) v = rtc_fmaxf(v, rtc_shfl_xor(v, o));
            if (t == 0) sh_red[32] = rtc_fmaxf(v, 1e-8f) / 127.0f;
        }
        __syncthreads();
        float q_s = sh_red[32];

        float rq = 1.0f / q_s;
        float rq2 = rq * 254.0f;
        int l1 = 0, l2 = 0;
        for (int i = t; i < nel; i += NUM_THREADS)
        {
            float a = rtc_h_to_f(sh_ah[i]);
            int v = rtc_float2int_rn(a * rq);
            v = RTC_MAX(-127, RTC_MIN(127, v));
            as[i] = ((u32)(u8)(i8) v) * 0x01010101u;
            l1 += v;
            if constexpr (residual)
            {
                float rr = a - q_s * (float) v;
                int v2 = rtc_float2int_rn(rr * rq2);
                v2 = RTC_MAX(-127, RTC_MIN(127, v2));
                as2[i] = ((u32)(u8)(i8) v2) * 0x01010101u;
                l2 += v2;
            }
        }
        RTC_UNROLL
        for (int o = 16; o > 0; o >>= 1)
        {
            l1 += rtc_shfl_xor(l1, o);
            l2 += rtc_shfl_xor(l2, o);
        }
        if ((t & 31) == 0) { ((int*) sh_red)[t >> 5] = l1; sh_red[16 + (t >> 5)] = rtc_int_as_float(l2); }
        __syncthreads();
        if (t < 32)
        {
            int v1 = t < (NUM_THREADS >> 5) ? ((int*) sh_red)[t] : 0;
            int v2 = t < (NUM_THREADS >> 5) ? rtc_float_as_int(sh_red[16 + t]) : 0;
            RTC_UNROLL
            for (int o = 16; o > 0; o >>= 1)
            {
                v1 += rtc_shfl_xor(v1, o);
                v2 += rtc_shfl_xor(v2, o);
            }
            if (t == 0)
            {
                qsr[0] = sh_red[32];
                ((int*) qsr)[1] = v1;
                ((int*) qsr)[2] = v2;
            }
        }
    }
    __syncthreads();
}

template <int M, bool c_fp32, bool residual>
RTC_INLINE void epilogue_group_sq
(
    const int* __restrict__ partials,
    const float* __restrict__ qsums,
    int pstride,
    int ksplit,
    int size_m,
    void* __restrict__ C,
    const rtc_half* __restrict__ svh,
    float* __restrict__ sh_tmp,
    int nb256,
    int size_n
)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = warp >> 1;
    if (warp >= 2 * M || row >= size_m) return;
    float k_inv  = rtc_h_to_f(rtc_h_from_u16(0x1eeeu));
    float k_bias = rtc_h_to_f(rtc_h_from_u16(0xc931u));
    float aff = 1024.0f * k_inv + k_bias;

    int base = nb256 * 256 + (warp & 1) * 128;
    float* tmp = sh_tmp + warp * 128;
    float acc[4] = {};
    float corr = 0.0f;
    for (int sl = 0; sl < ksplit; ++sl)
    {
        int idx = sl * M + row;
        float q_s = qsums[4 * idx];
        float suma = q_s * (float) ((const int*) qsums)[4 * idx + 1];
        const int* p = partials + (size_t) idx * pstride + base;
        RTC_UNROLL
        for (int i = 0; i < 4; ++i)
            acc[i] += q_s * (float) rtc_ldcg_i32(p + lane * 4 + i);
        if constexpr (residual)
        {
            float q2_s = q_s * (1.0f / 254.0f);
            suma += q2_s * (float) ((const int*) qsums)[4 * idx + 2];
            RTC_UNROLL
            for (int i = 0; i < 4; ++i)
                acc[i] += q2_s * (float) rtc_ldcg_i32(p + size_n + lane * 4 + i);
        }
        corr += aff * suma;
    }
    RTC_UNROLL
    for (int i = 0; i < 4; ++i)
        tmp[lane * 4 + i] = k_inv * acc[i] + corr;
    rtc_syncwarp();
    if constexpr (c_fp32)
        rtc_had_ff_r_128_inner<false, true>(tmp, ((float*) C) + (size_t) row * size_n + base, svh + base, 0.088388347648f);
    else
        rtc_had_fh_r_128_inner<false, true>(tmp, ((rtc_half*) C) + (size_t) row * size_n + base, svh + base, 0.088388347648f);
}

}  // namespace exl3_gemv_int8_rtc_ns

#if !IS_COOP

extern "C" __global__ __launch_bounds__(NUM_THREADS)
void exl3_gemv_int8_sq_rtc
(
    const rtc_half* __restrict__ A,
    const u16* __restrict__ B,
    void* __restrict__ C,
    const int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks,
    const rtc_half* __restrict__ suh,
    rtc_half* __restrict__ A_had,
    const rtc_half* __restrict__ svh
)
{
    constexpr int bits = BITS;
    constexpr int M = M_ROWS;
    constexpr bool c_fp32 = (C_FP32 != 0);
    constexpr bool residual = (RESIDUAL != 0);
    constexpr bool half_k = (HALF != 0);

    extern __shared__ u32 shmem[];

    int rows_total = size_k >> 4;
    int nb256_total = size_n / 256;
    int kmax = RTC_MAX(1, (int) gridDim.x / nb256_total);
    int r = RTC_CEIL_DIV(rows_total, kmax);
    int rows_per = (RTC_MAX(r, RTC_MIN(2 * r, 32)) + 7) & ~7;
    rows_per = RTC_MAX(rows_per, SQ_MINROWS);
    rows_per = RTC_MIN(rows_per, exl3_gemv_int8_rtc_ns::sq_rows_max(M, residual));
    rows_per = RTC_MIN(rows_per, (rows_total + 7) & ~7);
    int ksplit = RTC_CEIL_DIV(rows_total, rows_per);
    int units = nb256_total * ksplit;
    int slice_stride = rows_per * 16;
    int pstride = size_n * (residual ? 2 : 1);

    int* counters = locks;
    float* qsums = (float*) (locks + SQ_COUNTERS_CAP);
    int* partials = locks + SQ_WS_RESERVED;

    rtc_half* sh_ah = (rtc_half*) shmem;
    u32* sh_as = shmem + rows_per * 8;
    u32* sh_b = sh_as + slice_stride * M * (residual ? 2 : 1);
    float* sh_tmp = (float*) (sh_b + exl3_gemv_int8_rtc_ns::stage_bytes(bits, half_k) / 4);
    __shared__ float sh_red[33];
    __shared__ int sh_last;

    int t = threadIdx.x;
    int prev_slice = -1;
    for (int unit = blockIdx.x; unit < units; unit += gridDim.x)
    {
        int slice = unit / nb256_total;
        int nb256 = unit % nb256_total;
        int kb0 = slice * rows_per;
        int nrows = RTC_MIN(rows_per, rows_total - kb0);
        if (slice != prev_slice)
        {
            exl3_gemv_int8_rtc_ns::stage_slice<M, residual>(
                A, size_m, size_k, suh, qsums + 4 * slice * M,
                sh_ah, sh_as, slice_stride, sh_red, kb0, nrows);
            prev_slice = slice;
        }
        int* pacc = partials + (size_t) slice * M * pstride;
        if constexpr (bits == 4 && !half_k)
            exl3_gemv_int8_rtc_ns::unit_wide<M, residual, false>(B, pacc, pstride, sh_as, slice_stride, nb256, kb0, nrows, size_n);
        else if constexpr (bits >= 1 && bits <= 3 && !half_k)
            exl3_gemv_int8_rtc_ns::unit_wide_4t<bits, M, residual, false>(B, pacc, pstride, sh_as, slice_stride, (int*) sh_tmp, nb256, kb0, nrows, size_n);
        else if constexpr (exl3_gemv_int8_rtc_ns::stage_smem(bits, half_k))
            exl3_gemv_int8_rtc_ns::unit_smem<bits, M, residual, false, half_k>(B, pacc, pstride, sh_as, slice_stride, sh_b, nb256, kb0, nrows, size_n);
        else
            exl3_gemv_int8_rtc_ns::unit_narrow<bits, M, residual, false, half_k>(B, pacc, pstride, sh_as, slice_stride, nb256, kb0, nrows, size_n);

        rtc_threadfence();
        __syncthreads();
        if (t == 0) sh_last = (rtc_atomic_add_i32(&counters[nb256], 1) == ksplit - 1) ? 1 : 0;
        __syncthreads();
        if (sh_last)
        {
            exl3_gemv_int8_rtc_ns::epilogue_group_sq<M, c_fp32, residual>(
                partials, qsums, pstride, ksplit, size_m, C, svh, sh_tmp, nb256, size_n);
            if (t == 0) counters[nb256] = 0;
            __syncthreads();
        }
    }
}

#else

extern "C" __global__ __launch_bounds__(NUM_THREADS)
void exl3_gemv_int8_coop_rtc
(
    const rtc_half* __restrict__ A,
    const u16* __restrict__ B,
    void* __restrict__ C,
    const int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks,
    const rtc_half* __restrict__ suh,
    rtc_half* __restrict__ A_had,
    const rtc_half* __restrict__ svh
)
{
    constexpr int bits = BITS;
    constexpr bool c_fp32 = (C_FP32 != 0);
    constexpr bool residual = (RESIDUAL != 0);
    constexpr bool half_k = (HALF != 0);

    extern __shared__ u32 shmem[];

    // locks points to ws_base + COOP_BARRIER_OFFSET:
    //   [0..3]  : dedicated self-resetting grid barrier (untouched by sq)
    //   [4..]   : [2*size_n accs][4*size_m qsums][gridDim.x partial_max]
    u32* grid_barrier = (u32*) locks;
    int* accs = locks + 4;
    float* qsums = (float*) (accs + 2 * size_n);
    float* partial_max = qsums + 4 * size_m;

    // Phase 1a: input Hadamard + zero accumulators + per-block partial max for m == 1
    {
        __shared__ float sh_m[32];
        int total_warps = size_m * size_k / 128;
        int warps_grid = gridDim.x * NUM_THREADS / 32;
        int this_warp = threadIdx.x / 32 + NUM_THREADS / 32 * blockIdx.x;
        int lane = threadIdx.x & 31;
        float mx = 0.0f;
        for (; this_warp < total_warps; this_warp += warps_grid)
        {
            rtc_had_hf_r_128_inner<true, false>
            (
                A + this_warp * 128,
                A_had + this_warp * 128,
                suh + (this_warp * 128) % size_k,
                0.088388347648f
            );
            if (size_m == 1)
            {
                rtc_syncwarp();
                const rtc_half2* h2 = (const rtc_half2*) (A_had + this_warp * 128);
                RTC_UNROLL
                for (int i = 0; i < 2; ++i)
                {
                    rtc_half2 v = h2[lane * 2 + i];
                    mx = rtc_fmaxf(mx, rtc_fabsf(rtc_h2_lo_f(v)));
                    mx = rtc_fmaxf(mx, rtc_fabsf(rtc_h2_hi_f(v)));
                }
            }
        }
        if (size_m == 1)
        {
            RTC_UNROLL
            for (int o = 16; o > 0; o >>= 1) mx = rtc_fmaxf(mx, rtc_shfl_xor(mx, o));
            if (lane == 0) sh_m[threadIdx.x >> 5] = mx;
            __syncthreads();
            if (threadIdx.x < 32)
            {
                float v = threadIdx.x < (NUM_THREADS >> 5) ? sh_m[threadIdx.x] : 0.0f;
                RTC_UNROLL
                for (int o = 16; o > 0; o >>= 1) v = rtc_fmaxf(v, rtc_shfl_xor(v, o));
                if (threadIdx.x == 0) partial_max[blockIdx.x] = v;
            }
        }
        int tg = blockIdx.x * NUM_THREADS + threadIdx.x;
        for (int i = tg; i < 2 * size_n; i += gridDim.x * NUM_THREADS) accs[i] = 0;
    }
    rtc_grid_sync(grid_barrier);

    // Phase 1b (m > 1 only): per-row activation scale and exact sums
    if (size_m > 1)
    {
        __shared__ float sh_r[33];
        for (int row = blockIdx.x; row < size_m; row += gridDim.x)
        {
            const rtc_half* Ar = A_had + (size_t) row * size_k;
            int t = threadIdx.x;
            float mx = 0.0f;
            for (int i = t; i < size_k; i += NUM_THREADS) mx = rtc_fmaxf(mx, rtc_fabsf(rtc_h_to_f(Ar[i])));
            RTC_UNROLL
            for (int o = 16; o > 0; o >>= 1) mx = rtc_fmaxf(mx, rtc_shfl_xor(mx, o));
            if ((t & 31) == 0) sh_r[t >> 5] = mx;
            __syncthreads();
            if (t < 32)
            {
                float v = t < (NUM_THREADS >> 5) ? sh_r[t] : 0.0f;
                RTC_UNROLL
                for (int o = 16; o > 0; o >>= 1) v = rtc_fmaxf(v, rtc_shfl_xor(v, o));
                if (t == 0) sh_r[32] = rtc_fmaxf(v, 1e-8f) / 127.0f;
            }
            __syncthreads();
            exl3_gemv_int8_rtc_ns::row_sums<residual>(Ar, sh_r[32], size_k, qsums + 4 * row);
        }
        rtc_grid_sync(grid_barrier);
    }

    int rows_total = size_k >> 4;
    int nb256_total = size_n / 256;
    int smem_rows_max = residual ? 384 : 768;
    int ksplit = RTC_CEIL_DIV(4 * (int) gridDim.x, nb256_total);
    ksplit = RTC_MAX(ksplit, RTC_CEIL_DIV(rows_total, smem_rows_max));
    ksplit = RTC_MIN(ksplit, rows_total);
    int rows_per = RTC_CEIL_DIV(rows_total, ksplit);
    int units = nb256_total * ksplit;

    u32* sh_as = shmem;
    u32* sh_as2 = shmem + rows_per * 16;
    u32* sh_b = shmem + rows_per * 16 * (residual ? 2 : 1);

    __shared__ float sh_q[33];

    for (int row = 0; row < size_m; ++row)
    {
        const rtc_half* Ar = A_had + (size_t) row * size_k;
        const float* qrow = qsums + 4 * row;

        float q_row;
        if (size_m == 1)
        {
            float v = 0.0f;
            for (int i = threadIdx.x; i < (int) gridDim.x; i += NUM_THREADS) v = rtc_fmaxf(v, partial_max[i]);
            RTC_UNROLL
            for (int o = 16; o > 0; o >>= 1) v = rtc_fmaxf(v, rtc_shfl_xor(v, o));
            if ((threadIdx.x & 31) == 0) sh_q[threadIdx.x >> 5] = v;
            __syncthreads();
            if (threadIdx.x < 32)
            {
                float w = threadIdx.x < (NUM_THREADS >> 5) ? sh_q[threadIdx.x] : 0.0f;
                RTC_UNROLL
                for (int o = 16; o > 0; o >>= 1) w = rtc_fmaxf(w, rtc_shfl_xor(w, o));
                if (threadIdx.x == 0) sh_q[32] = rtc_fmaxf(w, 1e-8f) / 127.0f;
            }
            __syncthreads();
            q_row = sh_q[32];
            if (blockIdx.x == 0)
                exl3_gemv_int8_rtc_ns::row_sums<residual>(Ar, q_row, size_k, qsums);
        }
        else q_row = qrow[0];

        int prev_slice = -1;
        for (int unit = blockIdx.x; unit < units; unit += gridDim.x)
        {
            int slice = unit / nb256_total;
            int nb256 = unit % nb256_total;
            int kb0 = slice * rows_per;
            int nrows = RTC_MIN(rows_per, rows_total - kb0);
            if (slice != prev_slice)
            {
                exl3_gemv_int8_rtc_ns::stage_splats<residual>(Ar, q_row, sh_as, sh_as2, kb0, nrows);
                prev_slice = slice;
            }
            if constexpr (bits == 4 && !half_k)
                exl3_gemv_int8_rtc_ns::unit_wide<1, residual>(B, accs, 0, sh_as, rows_per * 16, nb256, kb0, nrows, size_n);
            else if constexpr (bits >= 1 && bits <= 3 && !half_k)
                exl3_gemv_int8_rtc_ns::unit_wide_4t<bits, 1, residual, true>(B, accs, 0, sh_as, rows_per * 16, nullptr, nb256, kb0, nrows, size_n);
            else if constexpr (exl3_gemv_int8_rtc_ns::stage_smem(bits, half_k))
                exl3_gemv_int8_rtc_ns::unit_smem<bits, 1, residual, true, half_k>(B, accs, 0, sh_as, rows_per * 16, sh_b, nb256, kb0, nrows, size_n);
            else
                exl3_gemv_int8_rtc_ns::unit_narrow<bits, 1, residual, true, half_k>(B, accs, 0, sh_as, rows_per * 16, nb256, kb0, nrows, size_n);
        }
        rtc_grid_sync(grid_barrier);

        void* C_row = c_fp32 ? (void*) (((float*) C) + (size_t) row * size_n)
                             : (void*) (((rtc_half*) C) + (size_t) row * size_n);
        exl3_gemv_int8_rtc_ns::epilogue<c_fp32, residual>(accs, C_row, qrow, svh, (float*) shmem, size_n, 1.0f);

        if (row + 1 < size_m) rtc_grid_sync(grid_barrier);
    }
}

#endif
