#pragma once

#include "codebook.cuh"

__device__ __forceinline__ uint32_t fshift(const uint32_t b, const uint32_t a, int shift)
{
     uint64_t merged = ((uint64_t)a << 32) | (uint64_t) b;
     return (uint32_t)(merged >> shift);

    // Conditional funnel shift is somehow no longer faster
    // if (shift < 32) return __funnelshift_r(b, a, shift);
    // return a >> (shift - 32);
}

template <int bits, int cb>
__device__ __forceinline__ half dq(const uint32_t* ptr, int t_offset)
{
    int b0 = t_offset * bits + bits - 16 + 256 * bits;  // bit index, start of word0
    int b1 = b0 + 16;                                   // bit index, end of word0
    int i0 = b0 / 32;                                   // uint32 containing first bit of word0
    int i1 = (b1 - 1) / 32;                             // uint32 containing last bit of word0, may be == i0
    int s0 = (i1 + 1) * 32 - b1;                        // shift value to align word1 to 32-bit boundary

    // Load 32 or 64 bits containing word0
    uint32_t a = ptr[i0 % (bits * 256 / 32)];
    uint32_t b = ptr[i1 % (bits * 256 / 32)];

    // Shift into place
    uint32_t w0 = __funnelshift_r(b, a, s0) & 0xffff;
    return decode_3inst<cb>(w0);
}

template <int bits, int cb>
__device__ __forceinline__ half2 dq2(const uint32_t* ptr, int t_offset)
{
    int b0 = t_offset * bits + bits - 16 + 256 * bits;  // bit index, start of word0
    int b1 = b0 + 16;                                   // bit index, end of word0
    int i0 = b0 / 32;                                   // uint32 containing first bit of word0
    int i1 = (b1 - 1) / 32;                             // uint32 containing last bit of word0, may be == i0
    int s0 = (i1 + 1) * 32 - b1;                        // shift value to align word1 to 32-bit boundary

    // Load 32 or 64 bits containing word0
    uint32_t a = ptr[i0 % (bits * 256 / 32)];
    uint32_t b = ptr[i1 % (bits * 256 / 32)];

    // Shift into place
    uint32_t w1 = __funnelshift_r(b, a, s0)        & 0xffff;
    uint32_t w0 = __funnelshift_r(b, a, s0 + bits) & 0xffff;
    return decode_3inst_2<cb>(w0, w1);
}

template <int words>
__device__ __forceinline__ int dq_wrap_idx(int i)
{
    return i >= words ? i - words : i;
}

template <int bits, int cb>
__device__ __forceinline__ void dq4(const uint32_t* ptr, int t_offset, FragB& frag)
{
    constexpr int words = bits * 256 / 32;
    int b0 = (t_offset + 257) * bits - 16;      // start of first word
    int b1 = b0 + 3 * bits;                     // start of last word
    int b2 = b1 + 16;                           // end of last word
    int i0 = b0 >> 5;                           // uint32 containing first bit of first word
    int i2 = (b2 - 1) >> 5;                     // uint32 containing last bit of last word, may be == i0
    int s2 = (-b2) & 31;                        // shift value to align last word to 32-bit boundary

    uint32_t a = ptr[dq_wrap_idx<words>(i0)];
    uint32_t b = ptr[dq_wrap_idx<words>(i2)];
    uint32_t w3 = __funnelshift_r(b, a, s2)   & 0xffff;
    uint32_t w2 = fshift(b, a, s2 + bits)     & 0xffff;
    uint32_t w1 = fshift(b, a, s2 + bits * 2) & 0xffff;
    uint32_t w0 = fshift(b, a, s2 + bits * 3) & 0xffff;
    half2 d0d1 = decode_3inst_2<cb>(w0, w1);
    half2 d2d3 = decode_3inst_2<cb>(w2, w3);
    frag[0] = d0d1;
    frag[1] = d2d3;
}

template <int bits, int cb>
__device__ __forceinline__ void dq2x2(const uint32_t* ptr, int t_offset, FragB& frag)
{
    constexpr int words = bits * 256 / 32;
    #pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        int b0 = (t_offset + 2 * i + 257) * bits - 16;  // start of first word
        int b1 = b0 + 1 * bits;                         // start of last word
        int b2 = b1 + 16;                               // end of last word
        int i0 = b0 >> 5;                               // uint32 containing first bit of first word
        int i2 = (b2 - 1) >> 5;                         // uint32 containing last bit of last word, may be == i0
        int s2 = (-b2) & 31;                            // shift value to align last word to 32-bit boundary

        uint32_t a = ptr[dq_wrap_idx<words>(i0)];
        uint32_t b = ptr[dq_wrap_idx<words>(i2)];
        uint32_t w1 = __funnelshift_r(b, a, s2) & 0xffff;
        uint32_t w0 = fshift(b, a, s2 + bits)   & 0xffff;
        half2 d0d1 = decode_3inst_2<cb>(w0, w1);
        frag[i] = d0d1;
    }
}

template <int bits, int cb, int align>
__device__ __forceinline__ void dq8(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    constexpr int words = bits * 256 / 32;
    int b1 = (t_offset + 257) * bits;               // end of first word
    int b0 = b1 - 16;                               // start of first word
    int b2 = b1 + bits * 7;
    int i0 = b0 >> 5;                               // uint32 containing first bit of word0
    int i2 = (b2 - 1) >> 5;                         // uint32 containing last bit of word0, may be == i0
    int s2 = (-b2) & 31;                            // shift value to align last word to 32-bit boundary

    uint32_t a = ptr[dq_wrap_idx<words>(i0)];
    uint32_t b = ptr[dq_wrap_idx<words>(i2)];
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (align == 1)
    {
        w7 = __funnelshift_r(b, a, s2);
        w6 = fshift(b, a, s2 + bits);
        w5 = fshift(b, a, s2 + bits * 2);
        w4 = fshift(b, a, s2 + bits * 3);
        w3 = fshift(b, a, s2 + bits * 4);
        w2 = fshift(b, a, s2 + bits * 5);
        w1 = fshift(b, a, s2 + bits * 6);
        w0 = fshift(b, a, s2 + bits * 7);
    }
    if constexpr (align == 2)
    {
        w7 = __funnelshift_r(b, a, s2);
        w6 = w7 >> bits;
        w5 = fshift(b, a, s2 + bits * 2);
        w4 = w5 >> bits;
        w3 = fshift(b, a, s2 + bits * 4);
        w2 = w3 >> bits;
        w1 = fshift(b, a, s2 + bits * 6);
        w0 = w1 >> bits;
    }
    if constexpr (align == 4)
    {
        w7 = __funnelshift_r(b, a, s2);
        w6 = w7 >> bits;
        w5 = w6 >> bits;
        w4 = w5 >> bits;
        w3 = fshift(b, a, s2 + bits * 4);
        w2 = w3 >> bits;
        w1 = w2 >> bits;
        w0 = w1 >> bits;
    }
    if constexpr (align == 8)
    {
        w7 = __funnelshift_r(b, a, s2);
        w6 = w7 >> bits;
        w5 = w6 >> bits;
        w4 = w5 >> bits;
        w3 = w4 >> bits;
        w2 = w3 >> bits;
        w1 = w2 >> bits;
        w0 = w1 >> bits;
    }
    half2 d0d1 = decode_3inst_2<cb>(w0 & 0xffff, w1 & 0xffff);
    half2 d2d3 = decode_3inst_2<cb>(w2 & 0xffff, w3 & 0xffff);
    half2 d4d5 = decode_3inst_2<cb>(w4 & 0xffff, w5 & 0xffff);
    half2 d6d7 = decode_3inst_2<cb>(w6 & 0xffff, w7 & 0xffff);
    frag0[0] = d0d1;
    frag0[1] = d2d3;
    frag1[0] = d4d5;
    frag1[1] = d6d7;
}

template <int cb>
__device__ __forceinline__ void dq8_aligned_4bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    uint32_t i0, i1, a, b, s, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 3;
    i0 = (i1 + 31) & 31;
    a = ptr[i0];
    b = ptr[i1];
    FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 4);
    BFE16_IMM(w5, b, 8);
    BFE16_IMM(w4, b, 12);
    BFE16_IMM(w3, b, 16);
    w2 = s & 0xffff;
    BFE16_IMM(w1, s, 4);
    BFE16_IMM(w0, s, 8);
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}


template <int cb>
__device__ __forceinline__ void dq8_aligned_2bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    uint32_t i0, i1, a, b, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 4;
    i0 = (i1 + 15) & 15;
    a = ptr[i0];
    b = ptr[i1];
    b = __funnelshift_r(b, a, ((~t_offset) & 8) << 1);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 2);
    BFE16_IMM(w5, b, 4);
    BFE16_IMM(w4, b, 6);
    BFE16_IMM(w3, b, 8);
    BFE16_IMM(w2, b, 10);
    BFE16_IMM(w1, b, 12);
    BFE16_IMM(w0, b, 14);
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}


template <int cb>
__device__ __forceinline__ void dq8_aligned_1bit(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    uint32_t i0, i1, a, b, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 5;
    i0 = (i1 + 7) & 7;
    a = ptr[i0];
    b = ptr[i1];
    b = __funnelshift_r(b, a, (~t_offset) & 24);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 1);
    BFE16_IMM(w5, b, 2);
    BFE16_IMM(w4, b, 3);
    BFE16_IMM(w3, b, 4);
    BFE16_IMM(w2, b, 5);
    BFE16_IMM(w1, b, 6);
    BFE16_IMM(w0, b, 7);
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}



template <int cb>
__device__ __forceinline__ void dq8_aligned_4bits_bfe64(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    int i1 = t_offset / 8;
    int i0 = (i1 + 31) % 32;
    uint32_t a = ptr[i0];
    uint32_t b = ptr[i1];
    uint32_t w7 = bfe64(b, a, 0, 16);
    uint32_t w6 = bfe64(b, a, 4, 16);
    uint32_t w5 = bfe64(b, a, 8, 16);
    uint32_t w4 = bfe64(b, a, 12, 16);
    uint32_t w3 = bfe64(b, a, 16, 16);
    uint32_t w2 = bfe64(b, a, 20, 16);
    uint32_t w1 = bfe64(b, a, 24, 16);
    uint32_t w0 = bfe64(b, a, 28, 16);
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}


// Half-integer bitrate KA + 0.5 (mul1 codebook): positions alternate KA and KA + 1 bits (odd positions carry the
// extra bit), so 8 consecutive positions starting at an even index take 8 * KA + 4 bits and a lane's window
// ends are fixed. Two groups of four windows, each spanning 18 + 3 * KA <= 27 bits = at most two 32-bit words:
// one funnel shift per group, the other three windows derived by shifting the 32-bit result
template <int POS>
__device__ __forceinline__ uint32_t bfe16_const(uint32_t src)
{
#if defined(USE_ROCM)
    return (src >> POS) & 0xffffu;
#else
    if constexpr (POS == 0) return src & 0xffffu;
    else if constexpr (POS == 16) return src >> 16;
    else if constexpr (POS == 8) return __byte_perm(src, 0u, 0x7721u);
    else
    {
        uint32_t dst;
        asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(POS));
        return dst;
    }
#endif
}

template <int KA, int cb>
__device__ __forceinline__ void dq8_half(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    constexpr int bits2 = 2 * KA + 1;                       // bits per two positions
    constexpr int words = 4 * bits2;                        // uint32 per 256-weight tile
    constexpr int gspan = 18 + 3 * KA;                      // bits spanned by four windows
    const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;   // end bit of window 7 (+ one tile for the wrap)
    const int e3 = e7 - 2 * bits2;                                // end bit of window 3
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    {
        int hi = (e7 - 1) >> 5, lo = (e7 - gspan) >> 5, s = (-e7) & 31;
        uint32_t a = ptr[dq_wrap_idx<words>(lo)], b = ptr[dq_wrap_idx<words>(hi)];
        uint32_t t = __funnelshift_r(b, a, s);
        w7 = t & 0xffffu;
        w6 = bfe16_const<KA + 1>(t);
        w5 = bfe16_const<2 * KA + 1>(t);
        w4 = bfe16_const<3 * KA + 2>(t);
    }
    {
        int hi = (e3 - 1) >> 5, lo = (e3 - gspan) >> 5, s = (-e3) & 31;
        uint32_t a = ptr[dq_wrap_idx<words>(lo)], b = ptr[dq_wrap_idx<words>(hi)];
        uint32_t t = __funnelshift_r(b, a, s);
        w3 = t & 0xffffu;
        w2 = bfe16_const<KA + 1>(t);
        w1 = bfe16_const<2 * KA + 1>(t);
        w0 = bfe16_const<3 * KA + 2>(t);
    }
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}


// 5 bpw (40 uint32/tile): 8 consecutive 16-bit windows span 51 bits across 3 consecutive words,
// with right-alignment shift in {0, 8, 16, 24}. Replaces 2x dq4 (4 loads + 6x 64-bit fshift).
template <int cb>
__device__ __forceinline__ void dq8_5bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    const int lane = t_offset >> 3;
    const int idx2 = ((40 * lane + 1319) >> 5) - 40;
    const int idx1 = idx2 - 1;
    const int idx0 = idx1 ? idx1 - 1 : 39;
    const uint32_t u0 = ptr[idx0];
    const uint32_t u1 = ptr[idx1];
    const uint32_t u2 = ptr[idx2];
    const int sh = (24 - (lane << 3)) & 31;
    const uint32_t lo  = __funnelshift_r(u2, u1, sh);
    const uint32_t mid = __funnelshift_r(u1, u0, sh);
    uint32_t m0, w0, w1, w2, w3, w4, w5, w6, w7;
    FSHF_IMM(m0, lo, mid, 20);
    w7 = lo & 0xffffu;
    BFE16_IMM(w6, lo, 5);
    BFE16_IMM(w5, lo, 10);
    BFE16_IMM(w4, lo, 15);
    w3 = m0 & 0xffffu;
    BFE16_IMM(w2, m0, 5);
    BFE16_IMM(w1, m0, 10);
    BFE16_IMM(w0, m0, 15);
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}


// 6 bpw (48 uint32/tile): 8 consecutive 16-bit windows span 58 bits across 3 consecutive words,
// with right-alignment shift in {0, 16}. Replaces 2x dq4 (4 loads + 6x 64-bit fshift).
template <int cb>
__device__ __forceinline__ void dq8_6bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    const int lane = t_offset >> 3;
    const int idx2 = ((48 * lane + 1583) >> 5) - 48;
    const int idx1 = idx2 - 1;
    const int idx0 = idx1 ? idx1 - 1 : 47;
    const uint32_t u0 = ptr[idx0];
    const uint32_t u1 = ptr[idx1];
    const uint32_t u2 = ptr[idx2];
    const int sh = (lane & 1) ? 0 : 16;
    const uint32_t lo  = __funnelshift_r(u2, u1, sh);
    const uint32_t mid = __funnelshift_r(u1, u0, sh);
    uint32_t m0, w0, w1, w2, w3, w4, w5, w6, w7;
    FSHF_IMM(m0, lo, mid, 18);
    w7 = lo & 0xffffu;
    BFE16_IMM(w6, lo, 6);
    BFE16_IMM(w5, lo, 12);
    w4 = m0 & 0xffffu;
    BFE16_IMM(w3, m0, 6);
    BFE16_IMM(w2, m0, 12);
    BFE16_IMM(w1, mid, 4);
    BFE16_IMM(w0, mid, 10);
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}


// 7 bpw (56 uint32/tile): 8 consecutive 16-bit windows span 65 bits, always contained in 3 consecutive
// words with right-alignment shift in {0, 8, 16, 24}. Replaces 4x dq2x2 (8 modulos + 8 smem loads).
template <int cb>
__device__ __forceinline__ void dq8_7bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    const int lane = t_offset >> 3;
    const int i0 = (56 * lane + 1783) >> 5;
    const int idx0 = i0 >= 56 ? i0 - 56 : i0;
    const int idx1 = idx0 == 55 ? 0 : idx0 + 1;
    const int idx2 = idx1 == 55 ? 0 : idx1 + 1;
    const uint32_t u0 = ptr[idx0];
    const uint32_t u1 = ptr[idx1];
    const uint32_t u2 = ptr[idx2];
    const int sh = ((lane + 1) & 3) << 3;
    const uint32_t lo  = __funnelshift_r(u2, u1, sh);
    const uint32_t mid = __funnelshift_r(u1, u0, sh);
    const uint32_t hi  = u0 >> sh;
    uint32_t m0, w0, w1, w2, w3, w4, w5, w6, w7;
    FSHF_IMM(m0, lo, mid, 21);
    w7 = lo & 0xffffu;
    BFE16_IMM(w6, lo, 7);
    BFE16_IMM(w5, lo, 14);
    w4 = m0 & 0xffffu;
    BFE16_IMM(w3, m0, 7);
    BFE16_IMM(w2, m0, 14);
    BFE16_IMM(w1, mid, 10);
    FSHF_IMM(w0, mid, hi, 17);
    w0 &= 0xffffu;
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}


// 8 bpw (64 uint32/tile): 8 consecutive 16-bit windows span 72 bits across 3 consecutive words, byte-aligned.
template <int cb>
__device__ __forceinline__ void dq8_8bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    const int lane = t_offset >> 3;
    const uint32_t u0 = ptr[(2 * lane + 63) & 63];
    const uint32_t u1 = ptr[(2 * lane) & 63];
    const uint32_t u2 = ptr[(2 * lane + 1) & 63];
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    w7 = u2 & 0xffffu;
    BFE16_IMM(w6, u2, 8);
    BFE16_IMM(w5, u2, 16);
    FSHF_IMM(w4, u2, u1, 24);
    w4 &= 0xffffu;
    w3 = u1 & 0xffffu;
    BFE16_IMM(w2, u1, 8);
    BFE16_IMM(w1, u1, 16);
    FSHF_IMM(w0, u1, u0, 24);
    w0 &= 0xffffu;
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}


template <int bits, int cb, bool half_k = false>
__device__ __forceinline__ void dq_dispatch(const uint32_t* ptr, int idx, FragB& frag0, FragB& frag1)
{
    if constexpr (half_k)
    {
        dq8_half<bits, cb>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 1)
    {
        dq8_aligned_1bit<cb>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 2)
    {
        dq8_aligned_2bits<cb>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 3)
    {
        dq8<bits, cb, 4>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 4)
    {
        dq8_aligned_4bits<cb>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 5)
    {
        dq8_5bits<cb>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 6)
    {
        dq8_6bits<cb>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 7)
    {
        dq8_7bits<cb>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 8)
    {
        dq8_8bits<cb>(ptr, idx, frag0, frag1);
    }
}

// Compact packed lane-constant extraction metadata (1 reg) for hot loops calling
// dq_dispatch repeatedly with idx = lane_id << 3 (exl3_gemm_inner, reconstruct_had_tile,
// exl3_moe_coop_kernel). Hoists expensive non-pow2 wrap/index/shift math (K = 3, 5, 6, 7
// and half-integer rates) while keeping K = 1, 2, 4, 8 zero-overhead (trivial bitwise ops).
template <int bits, bool half_k = false>
struct DqLaneMeta
{
    uint32_t p0;

    __device__ __forceinline__ DqLaneMeta(int lane_id)
    {
        const int t_offset = lane_id << 3;
        p0 = (uint32_t) lane_id;
        if constexpr (half_k)
        {
            constexpr int bits2 = 2 * bits + 1;
            constexpr int words = 4 * bits2;
            constexpr int gspan = 18 + 3 * bits;
            const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
            const int e3 = e7 - 2 * bits2;
            uint32_t hi7 = (uint32_t) dq_wrap_idx<words>((e7 - 1) >> 5);
            uint32_t s7  = (uint32_t) ((-e7) & 31);
            if constexpr (bits <= 2)
            {
                // 1.5 and 2.5 bpw: all 8 weights span <= 34 bits and always fit in 2 consecutive words
                uint32_t lo7 = hi7 ? hi7 - 1u : (uint32_t) (words - 1);
                p0 = lo7 | (hi7 << 5) | (s7 << 10);
            }
            else
            {
                uint32_t lo7 = (uint32_t) dq_wrap_idx<words>((e7 - gspan) >> 5);
                uint32_t lo3 = (uint32_t) dq_wrap_idx<words>((e3 - gspan) >> 5);
                uint32_t hi3 = (uint32_t) dq_wrap_idx<words>((e3 - 1) >> 5);
                uint32_t s3  = (uint32_t) ((-e3) & 31);
                p0 = lo7 | (hi7 << 5) | (s7 << 10) | (lo3 << 15) | (hi3 << 20) | (s3 << 25);
            }
        }
        else if constexpr (bits == 3)
        {
            const int b1 = (t_offset + 257) * 3;
            const int b0 = b1 - 16;
            const int b2 = b1 + 21;
            uint32_t i0 = (uint32_t) dq_wrap_idx<24>(b0 >> 5);
            uint32_t i1 = (uint32_t) dq_wrap_idx<24>((b2 - 1) >> 5);
            uint32_t s0 = (uint32_t) ((-b2) & 31);
            p0 = i0 | (i1 << 5) | (s0 << 10);
        }
        else if constexpr (bits == 5)
        {
            const uint32_t idx2 = (uint32_t) (((40 * lane_id + 1319) >> 5) - 40);
            const uint32_t idx1 = idx2 - 1u;
            const uint32_t idx0 = idx1 ? idx1 - 1u : 39u;
            const uint32_t sh   = (uint32_t) ((24 - (lane_id << 3)) & 31);
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        }
        else if constexpr (bits == 6)
        {
            const uint32_t idx2 = (uint32_t) (((48 * lane_id + 1583) >> 5) - 48);
            const uint32_t idx1 = idx2 - 1u;
            const uint32_t idx0 = idx1 ? idx1 - 1u : 47u;
            const uint32_t sh   = (lane_id & 1) ? 0u : 16u;
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        }
        else if constexpr (bits == 7)
        {
            const int i0 = (56 * lane_id + 1783) >> 5;
            uint32_t idx0 = (uint32_t) (i0 >= 56 ? i0 - 56 : i0);
            uint32_t idx1 = idx0 == 55u ? 0u : idx0 + 1u;
            uint32_t idx2 = idx1 == 55u ? 0u : idx1 + 1u;
            uint32_t sh   = (uint32_t) (((lane_id + 1) & 3) << 3);
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        }
    }
};

template <int bits, int cb, bool half_k = false>
__device__ __forceinline__ void dq_dispatch_pre
(
    const uint32_t* ptr,
    const DqLaneMeta<bits, half_k>& m,
    FragB& frag0,
    FragB& frag1
)
{
    if constexpr (!half_k && (bits == 1 || bits == 2 || bits == 4 || bits == 8))
    {
        dq_dispatch<bits, cb, false>(ptr, (int) m.p0 << 3, frag0, frag1);
        return;
    }

    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (half_k && bits <= 2)
    {
        const uint32_t a = ptr[m.p0 & 31u];
        const uint32_t b = ptr[(m.p0 >> 5) & 31u];
        const int s0 = (int) ((m.p0 >> 10) & 31u);
        const uint32_t hi = a >> s0;
        uint32_t t7 = __funnelshift_r(b, a, s0);
        uint32_t t3;
        if constexpr (bits == 1)
        {
            FSHF_IMM(t3, t7, hi, 6);
            w7 = t7 & 0xffffu;
            BFE16_IMM(w6, t7, 2);
            BFE16_IMM(w5, t7, 3);
            BFE16_IMM(w4, t7, 5);
            w3 = t3 & 0xffffu;
            BFE16_IMM(w2, t3, 2);
            BFE16_IMM(w1, t3, 3);
            BFE16_IMM(w0, t3, 5);
        }
        else
        {
            FSHF_IMM(t3, t7, hi, 10);
            w7 = t7 & 0xffffu;
            BFE16_IMM(w6, t7, 3);
            BFE16_IMM(w5, t7, 5);
            BFE16_IMM(w4, t7, 8);
            w3 = t3 & 0xffffu;
            BFE16_IMM(w2, t3, 3);
            BFE16_IMM(w1, t3, 5);
            BFE16_IMM(w0, t3, 8);
        }
    }
    else if constexpr (half_k)
    {
        const uint32_t lo7 = m.p0 & 31u;
        const uint32_t hi7 = (m.p0 >> 5) & 31u;
        const uint32_t s7  = (m.p0 >> 10) & 31u;
        const uint32_t lo3 = (m.p0 >> 15) & 31u;
        const uint32_t hi3 = (m.p0 >> 20) & 31u;
        const uint32_t s3  = (m.p0 >> 25) & 31u;
        uint32_t t7 = __funnelshift_r(ptr[hi7], ptr[lo7], s7);
        w7 = t7 & 0xffffu;
        w6 = bfe16_const<bits + 1>(t7);
        w5 = bfe16_const<2 * bits + 1>(t7);
        w4 = bfe16_const<3 * bits + 2>(t7);
        uint32_t t3 = __funnelshift_r(ptr[hi3], ptr[lo3], s3);
        w3 = t3 & 0xffffu;
        w2 = bfe16_const<bits + 1>(t3);
        w1 = bfe16_const<2 * bits + 1>(t3);
        w0 = bfe16_const<3 * bits + 2>(t3);
    }
    else if constexpr (bits == 3)
    {
        const uint32_t a = ptr[m.p0 & 31u];
        const uint32_t b = ptr[(m.p0 >> 5) & 31u];
        const int s0 = (int) ((m.p0 >> 10) & 31u);
        const uint32_t hi = a >> s0;
        uint32_t t7 = __funnelshift_r(b, a, s0);
        uint32_t t3;
        FSHF_IMM(t3, t7, hi, 12);
        w7 = t7 & 0xffffu;
        BFE16_IMM(w6, t7, 3);
        BFE16_IMM(w5, t7, 6);
        BFE16_IMM(w4, t7, 9);
        w3 = t3 & 0xffffu;
        BFE16_IMM(w2, t3, 3);
        BFE16_IMM(w1, t3, 6);
        BFE16_IMM(w0, t3, 9);
    }
    else if constexpr (bits == 5)
    {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = (int) ((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        uint32_t m0;
        FSHF_IMM(m0, lo, mid, 20);
        w7 = lo & 0xffffu;
        BFE16_IMM(w6, lo, 5);
        BFE16_IMM(w5, lo, 10);
        BFE16_IMM(w4, lo, 15);
        w3 = m0 & 0xffffu;
        BFE16_IMM(w2, m0, 5);
        BFE16_IMM(w1, m0, 10);
        BFE16_IMM(w0, m0, 15);
    }
    else if constexpr (bits == 6)
    {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = (int) ((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        uint32_t m0;
        FSHF_IMM(m0, lo, mid, 18);
        w7 = lo & 0xffffu;
        BFE16_IMM(w6, lo, 6);
        BFE16_IMM(w5, lo, 12);
        w4 = m0 & 0xffffu;
        BFE16_IMM(w3, m0, 6);
        BFE16_IMM(w2, m0, 12);
        BFE16_IMM(w1, mid, 4);
        BFE16_IMM(w0, mid, 10);
    }
    else  // bits == 7
    {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = (int) ((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        const uint32_t hi  = u0 >> sh;
        uint32_t m0;
        FSHF_IMM(m0, lo, mid, 21);
        w7 = lo & 0xffffu;
        BFE16_IMM(w6, lo, 7); BFE16_IMM(w5, lo, 14);
        w4 = m0 & 0xffffu;
        BFE16_IMM(w3, m0, 7); BFE16_IMM(w2, m0, 14);
        BFE16_IMM(w1, mid, 10);
        FSHF_IMM(w0, mid, hi, 17);
        w0 &= 0xffffu;
    }

    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}

// Extract the 8 raw 16-bit trellis windows (w0..w7) for lane m, matching dq_dispatch_pre order.
// Used by reconstruct_int8_kernel to decode mul1 directly into signed int8 without fp16.
template <int bits, bool half_k = false>
__device__ __forceinline__ void dq_extract_w8_pre
(
    const uint32_t* ptr,
    const DqLaneMeta<bits, half_k>& m,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7
)
{
    if constexpr (half_k && bits <= 2)
    {
        const uint32_t a = ptr[m.p0 & 31u];
        const uint32_t b = ptr[(m.p0 >> 5) & 31u];
        const int s0 = (int) ((m.p0 >> 10) & 31u);
        const uint32_t hi = a >> s0;
        uint32_t t7 = __funnelshift_r(b, a, s0);
        uint32_t t3;
        if constexpr (bits == 1)
        {
            FSHF_IMM(t3, t7, hi, 6);
            w7 = t7 & 0xffffu;
            BFE16_IMM(w6, t7, 2); BFE16_IMM(w5, t7, 3); BFE16_IMM(w4, t7, 5);
            w3 = t3 & 0xffffu;
            BFE16_IMM(w2, t3, 2); BFE16_IMM(w1, t3, 3); BFE16_IMM(w0, t3, 5);
        }
        else
        {
            FSHF_IMM(t3, t7, hi, 10);
            w7 = t7 & 0xffffu;
            BFE16_IMM(w6, t7, 3); BFE16_IMM(w5, t7, 5); BFE16_IMM(w4, t7, 8);
            w3 = t3 & 0xffffu;
            BFE16_IMM(w2, t3, 3); BFE16_IMM(w1, t3, 5); BFE16_IMM(w0, t3, 8);
        }
    }
    else if constexpr (half_k)
    {
        const uint32_t lo7 = m.p0 & 31u;
        const uint32_t hi7 = (m.p0 >> 5) & 31u;
        const uint32_t s7  = (m.p0 >> 10) & 31u;
        const uint32_t lo3 = (m.p0 >> 15) & 31u;
        const uint32_t hi3 = (m.p0 >> 20) & 31u;
        const uint32_t s3  = (m.p0 >> 25) & 31u;
        uint32_t t7 = __funnelshift_r(ptr[hi7], ptr[lo7], s7);
        w7 = t7 & 0xffffu;
        w6 = bfe16_const<bits + 1>(t7);
        w5 = bfe16_const<2 * bits + 1>(t7);
        w4 = bfe16_const<3 * bits + 2>(t7);
        uint32_t t3 = __funnelshift_r(ptr[hi3], ptr[lo3], s3);
        w3 = t3 & 0xffffu;
        w2 = bfe16_const<bits + 1>(t3);
        w1 = bfe16_const<2 * bits + 1>(t3);
        w0 = bfe16_const<3 * bits + 2>(t3);
    }
    else if constexpr (bits == 1)
    {
        int t_offset = (int) m.p0 << 3;
        uint32_t i1 = t_offset >> 5;
        uint32_t i0 = (i1 + 7) & 7;
        uint32_t a = ptr[i0];
        uint32_t b = ptr[i1];
        b = __funnelshift_r(b, a, (~t_offset) & 24);
        w7 = b & 0xffffu;
        BFE16_IMM(w6, b, 1); BFE16_IMM(w5, b, 2); BFE16_IMM(w4, b, 3);
        BFE16_IMM(w3, b, 4); BFE16_IMM(w2, b, 5); BFE16_IMM(w1, b, 6); BFE16_IMM(w0, b, 7);
    }
    else if constexpr (bits == 2)
    {
        int t_offset = (int) m.p0 << 3;
        uint32_t i1 = t_offset >> 4;
        uint32_t i0 = (i1 + 15) & 15;
        uint32_t a = ptr[i0];
        uint32_t b = ptr[i1];
        b = __funnelshift_r(b, a, ((~t_offset) & 8) << 1);
        w7 = b & 0xffffu;
        BFE16_IMM(w6, b, 2); BFE16_IMM(w5, b, 4); BFE16_IMM(w4, b, 6);
        BFE16_IMM(w3, b, 8); BFE16_IMM(w2, b, 10); BFE16_IMM(w1, b, 12); BFE16_IMM(w0, b, 14);
    }
    else if constexpr (bits == 3)
    {
        const uint32_t a = ptr[m.p0 & 31u];
        const uint32_t b = ptr[(m.p0 >> 5) & 31u];
        const int s0 = (int) ((m.p0 >> 10) & 31u);
        const uint32_t hi = a >> s0;
        uint32_t t7 = __funnelshift_r(b, a, s0);
        uint32_t t3;
        FSHF_IMM(t3, t7, hi, 12);
        w7 = t7 & 0xffffu;
        BFE16_IMM(w6, t7, 3); BFE16_IMM(w5, t7, 6); BFE16_IMM(w4, t7, 9);
        w3 = t3 & 0xffffu;
        BFE16_IMM(w2, t3, 3); BFE16_IMM(w1, t3, 6); BFE16_IMM(w0, t3, 9);
    }
    else if constexpr (bits == 4)
    {
        uint32_t i1 = m.p0;
        uint32_t i0 = (i1 + 31) & 31;
        uint32_t a = ptr[i0];
        uint32_t b = ptr[i1];
        uint32_t s;
        FSHF_IMM(s, b, a, 20);
        w7 = b & 0xffffu;
        BFE16_IMM(w6, b, 4); BFE16_IMM(w5, b, 8); BFE16_IMM(w4, b, 12); BFE16_IMM(w3, b, 16);
        w2 = s & 0xffffu;
        BFE16_IMM(w1, s, 4); BFE16_IMM(w0, s, 8);
    }
    else if constexpr (bits == 5)
    {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = (int) ((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        uint32_t m0;
        FSHF_IMM(m0, lo, mid, 20);
        w7 = lo & 0xffffu;
        BFE16_IMM(w6, lo, 5); BFE16_IMM(w5, lo, 10); BFE16_IMM(w4, lo, 15);
        w3 = m0 & 0xffffu;
        BFE16_IMM(w2, m0, 5); BFE16_IMM(w1, m0, 10); BFE16_IMM(w0, m0, 15);
    }
    else if constexpr (bits == 6)
    {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = (int) ((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        uint32_t m0;
        FSHF_IMM(m0, lo, mid, 18);
        w7 = lo & 0xffffu;
        BFE16_IMM(w6, lo, 6); BFE16_IMM(w5, lo, 12);
        w4 = m0 & 0xffffu;
        BFE16_IMM(w3, m0, 6); BFE16_IMM(w2, m0, 12);
        BFE16_IMM(w1, mid, 4); BFE16_IMM(w0, mid, 10);
    }
    else if constexpr (bits == 7)
    {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = (int) ((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        const uint32_t hi  = u0 >> sh;
        uint32_t m0;
        FSHF_IMM(m0, lo, mid, 21);
        w7 = lo & 0xffffu;
        BFE16_IMM(w6, lo, 7); BFE16_IMM(w5, lo, 14);
        w4 = m0 & 0xffffu;
        BFE16_IMM(w3, m0, 7); BFE16_IMM(w2, m0, 14);
        BFE16_IMM(w1, mid, 10);
        FSHF_IMM(w0, mid, hi, 17);
        w0 &= 0xffffu;
    }
    else  // bits == 8
    {
        const uint32_t lane = m.p0;
        const uint32_t u0 = ptr[(2 * lane + 63) & 63];
        const uint32_t u1 = ptr[(2 * lane) & 63];
        const uint32_t u2 = ptr[(2 * lane + 1) & 63];
        w7 = u2 & 0xffffu;
        BFE16_IMM(w6, u2, 8); BFE16_IMM(w5, u2, 16);
        FSHF_IMM(w4, u2, u1, 24); w4 &= 0xffffu;
        w3 = u1 & 0xffffu;
        BFE16_IMM(w2, u1, 8); BFE16_IMM(w1, u1, 16);
        FSHF_IMM(w0, u1, u0, 24); w0 &= 0xffffu;
    }
}