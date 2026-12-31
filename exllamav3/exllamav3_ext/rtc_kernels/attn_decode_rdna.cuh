// Flash-decoding split kernel for AMD RDNA3 (gfx11) and RDNA4 (gfx12, wave32), a drop-in for the
// Triton _paged_attn_decode_split_kernel on quantized K/V caches: same launch arguments, same
// (program, split) decomposition, same partial_o / partial_ml layout, so the Triton combine kernel
// reduces its output unchanged (including static per-head sinks, asymmetric V_DIM, and fused gates).
//
// Shape / feature macros (defined by exllamav3/modules/attention_fn/rdna_paged.py via util/rtc.py):
//   QL          : query tokens per step
//   GROUP       : query heads per K/V head
//   NKV         : K/V heads
//   HD          : head_dim (128 or 256)
//   KB, VB      : K/V cache bits (2..8)
//   SCALE       : softmax scale
//   BLOCK_ROWS  : 16 or 32
//   CAUSAL      : 1 for causal masking, 0 for non-causal
//   WINDOW_LEFT : -1 for full attention, >= 0 for inclusive left sliding window (with split clamping)
//   SOFTCAP     : 0.0f for none, > 0.0f for tanh logit softcapping
//
// Keys never touch LDS (on gfx11, 4 half-wave shuffles form the 16-half WMMA B operand in registers).
// Weights use lazy max rescaling (HEADROOM = 8.0f -> 1 barrier per tile in the usual case).
// Values are unpacked 32 tokens at a time in wave-private LDS.

typedef unsigned int uint32_t;
#define INFINITY __builtin_inff()

#ifndef QL
#error "compiled by modules/attention_fn/rdna_paged.py"
#endif
#ifndef HEADROOM
#define HEADROOM 8.0f
#endif
#ifndef CAUSAL
#define CAUSAL 1
#endif
#ifndef WINDOW_LEFT
#define WINDOW_LEFT -1
#endif
#ifndef SOFTCAP
#define SOFTCAP 0.0f
#endif

typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef float f8 __attribute__((ext_vector_type(8)));
#define FI __device__ __forceinline__
#define UNROLL _Pragma("unroll")

#if defined(__GFX12__)
#define RDNA_GFX12 1
#else
#define RDNA_GFX12 0
#endif

constexpr int PAGE = 256, NW = HD / 64, TB = NW * 16, G = HD / 32;
constexpr int NR = QL * GROUP, H_BLOCKS = (NR + BLOCK_ROWS - 1) / BLOCK_ROWS;
constexpr int RT = BLOCK_ROWS / 16;
constexpr int KG = G / 2;
constexpr int VG = G / NW;
constexpr int VT = TB * VG / 32;
constexpr int VW = HD / NW / 4;
constexpr int DT = VW / 16 * 4;
constexpr float LOG2E = 1.4426950408889634f;
static_assert(HD % 64 == 0 && PAGE % TB == 0 && (BLOCK_ROWS == 16 || BLOCK_ROWS == 32), "head dim 128 or 256");
static_assert(KB >= 2 && KB <= 8 && VB >= 2 && VB <= 8, "bits must be 2..8");
constexpr int QSTR = HD + 8, PSTR = TB + 8, VSTR = 32 + 4;

// Row index inside a 16-row WMMA output tile C[v] for half-wave `hi`
FI int c_row(int t, int hi, int v)
{
#if RDNA_GFX12
    return t * 16 + hi * 8 + v;
#else
    return t * 16 + v * 2 + hi;
#endif
}

// 4 values (bits 4 * W wide, at the bottom of x) of one plane, one per byte
template <int W> FI uint32_t spread(uint32_t x)
{
    if constexpr (W == 8) return x;
    else if constexpr (W == 4) { x &= 0xffffu; x = (x | x << 8) & 0x00ff00ffu; return (x | x << 4) & 0x0f0f0f0fu; }
    else if constexpr (W == 2) { x &= 0xffu; x = (x | x << 12) & 0x000f000fu; return (x | x << 6) & 0x03030303u; }
    else return __mul24((int) (x & 0xfu), 0x204081) & 0x01010101u;
}
// Values 4 * o .. 4 * o + 3 of a group, raw, one per byte
template <int B> FI uint32_t raw4(const uint32_t* w, int o)
{
    uint32_t r = 0; int wb = 0;
    if constexpr (B & 8) { r = w[wb + o]; wb += 8; }
    if constexpr (B & 4) { r = r << 4 | spread<4>(w[wb + o / 2] >> (o % 2 * 16)); wb += 4; }
    if constexpr (B & 2) { r = r << 2 | spread<2>(w[wb + o / 4] >> (o % 4 * 8)); wb += 2; }
    if constexpr (B & 1) { r = r << 1 | spread<1>(w[wb] >> (o * 4)); }
    return r;
}
FI h2 as_h2(uint32_t x) { return __builtin_bit_cast(h2, x); }

// (1024 + raw) - (1024 + MID) is exact in fp16, 1024 + MID - 0.5 is not representable: never merge the two constants
template <int B> FI h2 dequant(uint32_t x, h2 scale, h2 half_scale)
{
#pragma clang fp reassociate(off) contract(off)
    const h2 v = as_h2(x) - (_Float16) (1024 + (1 << (B - 1)));
    return __builtin_elementwise_fma(v, scale, half_scale);
}

FI float fast_tanh(float u)
{
    const float a = u < 0.0f ? -u : u;
    const float e = __builtin_amdgcn_exp2f((-2.0f * LOG2E) * a);
    const float t = (1.0f - e) / (1.0f + e);
    return u < 0.0f ? -t : t;
}

FI float score_to_log2(float raw, float qk_mul, float qk_log2)
{
    if constexpr ((float)(SOFTCAP) > 0.0f)
    {
        constexpr float cap = (float)(SOFTCAP);
        constexpr float inv_cap = cap > 0.0f ? (1.0f / cap) : 0.0f;
        constexpr float cap_log2 = cap * LOG2E;
        return fast_tanh((raw * qk_mul) * inv_cap) * cap_log2;
    }
    return raw * qk_log2;
}

#if !RDNA_GFX12
// Combine hi=0's 8 halfs and hi=1's 8 halfs into a replicated 16-half gfx11 WMMA operand
FI h16 pair_h8_to_h16(h8 mine, int hi)
{
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    const u32x4 m = __builtin_bit_cast(u32x4, mine);
    u32x4 o;
    UNROLL for (int i = 0; i < 4; ++i) o[i] = __shfl_xor(m[i], 16);
    const h8 lo = hi ? __builtin_bit_cast(h8, o) : mine;
    const h8 hi8 = hi ? mine : __builtin_bit_cast(h8, o);
    h16 out;
    UNROLL for (int i = 0; i < 8; ++i) { out[i] = lo[i]; out[8 + i] = hi8[i]; }
    return out;
}
#endif

FI float lanes16_max(float v) { UNROLL for (int i = 8; i; i >>= 1) v = fmaxf(v, __shfl_xor(v, i)); return v; }
FI float lanes16_sum(float v) { UNROLL for (int i = 8; i; i >>= 1) v += __shfl_xor(v, i); return v; }

extern "C" __global__ __launch_bounds__(NW * 32) void attn_decode_split_rdna
(
    const _Float16* __restrict__ q, const uint32_t* __restrict__ kc, const uint32_t* __restrict__ vc,
    const int* __restrict__ block_table, const int* __restrict__ cache_seqlens, void* out,
    float* __restrict__ partial_o, float* __restrict__ partial_ml,
    const _Float16* __restrict__ ks, const _Float16* __restrict__ vs, const _Float16* __restrict__ h32,
    int split_len, int num_pages_per_seq, int num_splits, const float* sinks
)
{
    __shared__ __attribute__((aligned(16))) _Float16 qh[BLOCK_ROWS][QSTR];
    __shared__ __attribute__((aligned(16))) _Float16 pbuf[2][BLOCK_ROWS][PSTR];
    __shared__ __attribute__((aligned(16))) uint32_t vb[NW][VW][VSTR];
    __shared__ __attribute__((aligned(16))) _Float16 vsc[NW][VG][32];
    __shared__ float wmax[NW][BLOCK_ROWS];
    __shared__ int over[2];

    const int pid = blockIdx.x, split = blockIdx.y;
    if (split >= num_splits) return;
    const int bh = pid / H_BLOCKS, batch = bh / NKV, kvh = bh % NKV, row0 = pid % H_BLOCKS * BLOCK_ROWS;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int past = cache_seqlens[batch], total = past + QL, q0 = past;
    int n_start, n_end;
    if constexpr (WINDOW_LEFT >= 0)
    {
        int w_lo = max(past - WINDOW_LEFT, 0);
        w_lo = (w_lo / TB) * TB;
        const int span = max(total - w_lo, 0);
        const int w_span = ((span + num_splits - 1) / num_splits + TB - 1) / TB * TB;
        n_start = w_lo + split * w_span;
        n_end = min(n_start + w_span, total);
    }
    else
    {
        n_start = split * split_len;
        n_end = min(n_start + split_len, total);
    }

    const size_t slot = ((size_t) pid * num_splits + split) * BLOCK_ROWS;
    if (n_start >= n_end)
    {
        if (tid < BLOCK_ROWS) { float* p = partial_ml + (slot + tid) * 2; p[0] = -INFINITY; p[1] = 0.0f; }
        return;
    }

    // q, rotated like the keys (Hadamard over 32)
    for (int task = tid; task < BLOCK_ROWS * G; task += NW * 32)
    {
        const int lr = task / G, r = row0 + lr, g = task % G; float x[32];
        UNROLL for (int i = 0; i < 32; ++i) x[i] = r < NR ? (float) q[((size_t) (batch * QL + r % QL) * (NKV * GROUP) + kvh * GROUP + r / QL) * HD + g * 32 + i] : 0.0f;
        UNROLL for (int h = 1; h < 32; h <<= 1)
            UNROLL for (int i = 0; i < 32; ++i) if (!(i & h)) { float a = x[i], b = x[i + h]; x[i] = a + b; x[i + h] = a - b; }
        UNROLL for (int i = 0; i < 32; ++i) qh[lr][g * 32 + i] = (_Float16) (x[i] * 0.17677669529663687f);
    }
    over[tid & 1] = -1;
    __syncthreads();
    const float qk_mul = (float) (SCALE) / (float) (1 << (KB - 1));
    const float qk_log2 = qk_mul * LOG2E;

    float m[RT][8], l[RT][8]; f8 acc[RT][DT];
    UNROLL for (int t = 0; t < RT; ++t)
    {
        UNROLL for (int v = 0; v < 8; ++v) { m[t][v] = -INFINITY; l[t][v] = 0.0f; }
        UNROLL for (int d = 0; d < DT; ++d) acc[t][d] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int* bt = block_table + (size_t) batch * num_pages_per_seq;
    uint32_t kw[KG][KB], vw[VT][VB]; _Float16 kgs[KG], vgs[VT];
    auto fetch = [&](int tb)
    {
        const size_t row = (size_t) bt[tb / PAGE] * PAGE + tb % PAGE;     // a tile never straddles a page
        const size_t kt = row + wave * 16 + l16;
        UNROLL for (int g = 0; g < KG; ++g)
        {
            UNROLL for (int i = 0; i < KB; ++i) kw[g][i] = kc[kt * (NKV * G * KB) + (kvh * G + hi * KG + g) * KB + i];
            kgs[g] = ks[kt * (NKV * G) + kvh * G + hi * KG + g];
        }
        UNROLL for (int c = 0; c < VT; ++c)
        {
            const size_t t = row + lane + c / VG * 32, g = kvh * G + wave * VG + c % VG;
            UNROLL for (int i = 0; i < VB; ++i) vw[c][i] = vc[t * (NKV * G * VB) + g * VB + i];
            vgs[c] = vs[t * (NKV * G) + g];
        }
    };
    fetch(n_start);

    for (int tb = n_start, it = 0; tb < n_end; tb += TB, ++it)
    {
        // Values to this wave's piece of LDS, a byte each: vb[4-dim word][token]. First 32 tokens now, rest wait in registers
        uint32_t vlate[VT][VB]; _Float16 slate[VT];
        UNROLL for (int c = VG; c < VT; ++c) { UNROLL for (int i = 0; i < VB; ++i) vlate[c][i] = vw[c][i]; slate[c] = vgs[c]; }
        auto unpack = [&](int c, const uint32_t* w, _Float16 scale)
        {
            UNROLL for (int o = 0; o < 8; ++o) vb[wave][c % VG * 8 + o][lane] = raw4<VB>(w, o);
            vsc[wave][c % VG][lane] = scale;
        };
        UNROLL for (int c = 0; c < VG; ++c) unpack(c, vw[c], vgs[c]);

        // Scores of tokens tb + wave * 16 + l16
        f8 s[RT];
        UNROLL for (int t = 0; t < RT; ++t) s[t] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        UNROLL for (int g = 0; g < KG; ++g)
        {
            const h2 gs = {kgs[g], kgs[g]}, gh = gs * (_Float16) 0.5f;
            UNROLL for (int o = 0; o < 4; ++o)
            {
                h8 b;
                UNROLL for (int j = 0; j < 2; ++j)
                {
                    const uint32_t r = raw4<KB>(kw[g], o * 2 + j);
                    const h2 a = dequant<KB>(__builtin_amdgcn_perm(0x64646464u, r, 0x04010400u), gs, gh);
                    const h2 c = dequant<KB>(__builtin_amdgcn_perm(0x64646464u, r, 0x04030402u), gs, gh);
                    b[j * 4] = a.x; b[j * 4 + 1] = a.y; b[j * 4 + 2] = c.x; b[j * 4 + 3] = c.y;
                }
#if RDNA_GFX12
                UNROLL for (int t = 0; t < RT; ++t)
                    s[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(*(const h8*) &qh[t * 16 + l16][(hi * KG + g) * 32 + o * 8], b, s[t]);
#else
                const h16 b16 = pair_h8_to_h16(b, hi);
                UNROLL for (int t = 0; t < RT; ++t)
                {
                    const h8 a0 = *(const h8*) &qh[t * 16 + l16][g * 32 + o * 8];
                    const h8 a1 = *(const h8*) &qh[t * 16 + l16][(KG + g) * 32 + o * 8];
                    h16 a16;
                    UNROLL for (int i = 0; i < 8; ++i) { a16[i] = a0[i]; a16[8 + i] = a1[i]; }
                    s[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a16, b16, s[t]);
                }
#endif
            }
        }
        if (tb + TB < n_end) fetch(tb + TB);

        const int tok = tb + wave * 16 + l16;
        const bool hi_edge = CAUSAL ? (tb + TB > q0) : (tb + TB > n_end);
        const bool lo_edge = (WINDOW_LEFT >= 0) && (tb < q0 + (QL - 1) - WINDOW_LEFT);
        const bool edge = hi_edge || lo_edge;
        bool big = false;
        UNROLL for (int t = 0; t < RT; ++t)
            UNROLL for (int v = 0; v < 8; ++v)
            {
                const int lr = c_row(t, hi, v);
                const int r = row0 + lr;
                float x = score_to_log2(s[t][v], qk_mul, qk_log2);
                if (r >= NR)
                {
                    x = -INFINITY;
                }
                else if (edge)
                {
                    bool masked = (tok >= n_end);
                    if constexpr (CAUSAL) masked |= (tok > q0 + r % QL);
                    if constexpr (WINDOW_LEFT >= 0) masked |= (tok < q0 + r % QL - WINDOW_LEFT);
                    if (masked) x = -INFINITY;
                }
                s[t][v] = x;
                if (r < NR) big |= x > m[t][v] + HEADROOM;
            }
        if (big) over[it & 1] = it;
        auto weights = [&](f8* add)
        {
            UNROLL for (int t = 0; t < RT; ++t)
                UNROLL for (int v = 0; v < 8; ++v)
                {
                    const float p = m[t][v] == -INFINITY ? 0.0f : exp2f(s[t][v] - m[t][v]);
                    pbuf[it & 1][c_row(t, hi, v)][wave * 16 + l16] = (_Float16) p; add[t][v] = p;
                }
        };
        f8 add[RT];
        weights(add);
        __syncthreads();
        if (over[it & 1] == it)
        {
            UNROLL for (int t = 0; t < RT; ++t)
                UNROLL for (int v = 0; v < 8; ++v) { const float x = lanes16_max(s[t][v]); if (l16 == 0) wmax[wave][c_row(t, hi, v)] = x; }
            __syncthreads();
            UNROLL for (int t = 0; t < RT; ++t)
                UNROLL for (int v = 0; v < 8; ++v)
                {
                    const int lr = c_row(t, hi, v);
                    float x = m[t][v];
                    UNROLL for (int w = 0; w < NW; ++w) x = fmaxf(x, wmax[w][lr]);
                    const float a = m[t][v] == -INFINITY ? 0.0f : exp2f(m[t][v] - x);
                    l[t][v] *= a; m[t][v] = x;
                    UNROLL for (int d = 0; d < DT; ++d) acc[t][d][v] *= a;
                }
            weights(add);
            __syncthreads();
        }
        UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int v = 0; v < 8; ++v) l[t][v] += add[t][v];

        // acc += P V: tokens k * 16 .. +15, dims 4 * (d / 4 * 16 + l16) + d % 4 of this wave
        UNROLL for (int k = 0; k < TB / 16; ++k)
        {
            if (k && k % 2 == 0)
            {
                asm volatile("" ::: "memory");
                UNROLL for (int c = 0; c < VG; ++c) unpack(c, vlate[k / 2 * VG + c], slate[k / 2 * VG + c]);
                asm volatile("" ::: "memory");
            }
#if RDNA_GFX12
            h8 a[RT];
            UNROLL for (int t = 0; t < RT; ++t) a[t] = *(const h8*) &pbuf[it & 1][t * 16 + l16][k * 16 + hi * 8];
#else
            h16 a[RT];
            UNROLL for (int t = 0; t < RT; ++t) a[t] = *(const h16*) &pbuf[it & 1][t * 16 + l16][k * 16];
#endif
            UNROLL for (int d4 = 0; d4 < DT / 4; ++d4)
            {
                const int word = d4 * 16 + l16;
                const uint4* wp = (const uint4*) &vb[wave][word][k % 2 * 16 + hi * 8];
                const uint4 w0 = wp[0], w1 = wp[1];
                const uint32_t w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const h8 sc = *(const h8*) &vsc[wave][word >> 3][k % 2 * 16 + hi * 8];
                UNROLL for (int d = 0; d < 4; ++d)
                {
                    h8 b;
                    UNROLL for (int j = 0; j < 4; ++j)
                    {
                        const h2 g = {sc[2 * j], sc[2 * j + 1]};
                        const h2 x = dequant<VB>(__builtin_amdgcn_perm(w[2 * j + 1], w[2 * j], 0x0c040c00u + 0x00010001u * d) | 0x64006400u, g, g * (_Float16) 0.5f);
                        b[2 * j] = x.x; b[2 * j + 1] = x.y;
                    }
#if RDNA_GFX12
                    UNROLL for (int t = 0; t < RT; ++t) acc[t][d4 * 4 + d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[t], b, acc[t][d4 * 4 + d]);
#else
                    const h16 b16 = pair_h8_to_h16(b, hi);
                    UNROLL for (int t = 0; t < RT; ++t) acc[t][d4 * 4 + d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[t], b16, acc[t][d4 * 4 + d]);
#endif
                }
            }
        }
    }

    // Sums over the 16 lanes and the waves, then one partial per (row, split)
    __syncthreads();
    UNROLL for (int t = 0; t < RT; ++t)
        UNROLL for (int v = 0; v < 8; ++v) { const float x = lanes16_sum(l[t][v]); if (l16 == 0) wmax[wave][c_row(t, hi, v)] = x; }
    __syncthreads();
    UNROLL for (int t = 0; t < RT; ++t)
        UNROLL for (int v = 0; v < 8; ++v)
        {
            const int r = c_row(t, hi, v);
            const size_t at = slot + r;
            if (tid == hi * 16)
            {
                float x = 0.0f; UNROLL for (int w = 0; w < NW; ++w) x += wmax[w][r];
                partial_ml[at * 2] = m[t][v]; partial_ml[at * 2 + 1] = x;
            }
            UNROLL for (int d4 = 0; d4 < DT / 4; ++d4)
                *(float4*) &partial_o[at * HD + wave * (HD / NW) + (d4 * 16 + l16) * 4] =
                    make_float4(acc[t][d4 * 4][v] / (1 << (VB - 1)), acc[t][d4 * 4 + 1][v] / (1 << (VB - 1)), acc[t][d4 * 4 + 2][v] / (1 << (VB - 1)), acc[t][d4 * 4 + 3][v] / (1 << (VB - 1)));
        }
}
