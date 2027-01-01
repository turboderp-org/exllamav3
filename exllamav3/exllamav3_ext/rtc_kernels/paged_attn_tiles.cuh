// Prefill attention over a quantized (KB/VB in 2..8) or FP16 (KB=0, VB=0) K/V cache on CUDA
// tensor cores (sm_80+, mma.sync m16n8k16), in two kernels:
//   1. paged_attn_unpack (quantized) or paged_attn_pack_fp16 (FP16) turns a window of the cache
//      into fp16 tiles whose bytes are already in the order in which lanes want their mma operands.
//   2. paged_attn_tiles attends to the window, carrying fp32 partials (o, m, l) across windows;
//      the Triton combine kernel merges its splits (and applies static sinks / H32 inverse).
//
// Transport: sm_90+ uses TMA cp.async.bulk + mbarriers; sm_80..sm_89 uses cp.async.cg.shared.global
// + one __syncthreads() per tile. Supports compile-time CAUSAL, WINDOW_LEFT, SOFTCAP, and FP16/QUANT.

#include "paged_attn_common.cuh"

constexpr bool QUANT = (KB > 0 && VB > 0);
static_assert((KB == 0 && VB == 0) || (KB >= 2 && KB <= 8 && VB >= 2 && VB <= 8), "paged_attn_tiles: invalid KB/VB");

// For HD=512, pairs of warps cooperate on each 16-row query tile (DV_SPLIT=2): each warp owns half of K (KS_W=16)
// and half of V (VS_W=32), matching the HD=256 register footprint (128 FP32 acc + 64 Q regs) with zero spilling.
constexpr int DV_SPLIT = (HD == 512) ? 2 : 1;
constexpr int GROUPS = WARPS / DV_SPLIT;
constexpr int RW = (HD == 512) ? 16 : (4096 / HD), RT = RW / 16, ROWS = GROUPS * RW;
constexpr int KS = HD / 16, VS = HD / 8;                // mma steps of q @ K^T, and 8-dim fragments of p @ V
constexpr int KS_W = KS / DV_SPLIT, VS_W = VS / DV_SPLIT, GQ_W = GQ / DV_SPLIT;
static_assert(WARPS % DV_SPLIT == 0, "paged_attn_tiles: WARPS must be a multiple of DV_SPLIT");
static_assert(GROUPS <= 15, "paged_attn_tiles: named barrier count exceeds hardware limit");

// 16 tokens in fp16, as the mma operands of each lane: k [step] tokens 0-7 and 8-15, v [f / 2] fragments f and f + 1
struct Step { uint4 k[KS][32], v[VS / 2][32]; };
struct Tile { Step step[TILE / 16]; };

constexpr int UW = 4;

#if (KB > 0 && VB > 0)
// Quantized cache -> Tile[batch][K/V head][tile], skipping tiles past cache_seqlens[b] + q_len
// (or strictly before the sliding window) so unequal-length batches never dereference unused block_table entries.
extern "C" __global__ void __launch_bounds__(UW * 32) paged_attn_unpack
(
    Tile* __restrict__ tiles, const u32* __restrict__ k_cache, const u32* __restrict__ v_cache,
    const int* __restrict__ block_table, const u16* __restrict__ k_scales, const u16* __restrict__ v_scales,
    const int* __restrict__ cache_seqlens, int pages_per_seq, int window_start, int q_len
)
{
    const int batch = blockIdx.z;
    const int past = cache_seqlens[batch];
    const int total_b = past + q_len;
    const int token = window_start + blockIdx.x * TILE;
    if (token >= total_b) return;
    if constexpr (WINDOW_LEFT >= 0)
        if (token + TILE <= past - WINDOW_LEFT) return;

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, lq = lane % 4, ln = lane / 4;
    const size_t at = ((size_t) block_table[(size_t) batch * pages_per_seq + token / PAGE] * PAGE + token % PAGE) * W + blockIdx.y * G;
    Tile& tile = tiles[((size_t) batch * NKV + blockIdx.y) * gridDim.x + blockIdx.x];

    for (int w = warp; w < TILE / 8 * GQ; w += UW)      // K: 8 tokens (n), a quarter of the groups (g)
    {
        const int n = w / GQ, g = w % GQ, t = n * 8 + ln, group = lq * GQ + g;
        const bool ok = (token + t) < total_b;
        const u32 scale = ok ? (k_scales[at + t * W + group] * 0x10001u) : 0u;
        const u32* p = k_cache + (at + t * W + group) * KB;
        u32 x[KB];
        UNROLL for (int i = 0; i < KB; ++i) x[i] = ok ? p[i] : 0u;
        UNROLL for (int b = 0; b < 4; ++b)
        {
            Planes<KB> y; y.load(x, x + b / 2, x + plane4<KB>(b));
            UNROLL for (int odd = 0; odd < 2; ++odd)
            {
                const u32 z = y.bytes(b, odd);
                ((uint2*) &tile.step[n / 2].k[g * 8 + b * 2 + odd][lane])[n % 2] = ok
                    ? make_uint2(values<KB>(__byte_perm(z, 0x64646464u, 0x4140), scale), values<KB>(__byte_perm(z, 0x64646464u, 0x4342), scale))
                    : make_uint2(0u, 0u);
            }
        }
    }
    for (int w = warp; w < TILE / 16 * (G / 2); w += UW)      // V: 16 tokens (c), two groups (g)
    {
        const int c = w / (G / 2), g = w % (G / 2), group = g * 2 + ln / 4, o = ln % 4; u32 e[4], d[4], scale[2];
        UNROLL for (int i = 0; i < 4; ++i)
        {
            const int t = c * 16 + lq * 2 + i % 2 + i / 2 * 8;
            const bool ok = (token + t) < total_b;
            const u32* p = v_cache + (at + t * W + group) * VB;
            u32 vs = ok ? (u32) v_scales[at + t * W + group] : 0u;
            if (ok) { Planes<VB> y; y.load(p, p + o / 2, p + plane4<VB>(o)); e[i] = y.bytes(o, 0); d[i] = y.bytes(o, 1); }
            else    { e[i] = 0u; d[i] = 0u; }
            scale[i / 2] = i % 2 ? (scale[i / 2] | (vs << 16)) : vs;
        }
        UNROLL for (int f = 0; f < 8; ++f)
        {
            const u32* y = f % 2 ? d : e; const int byte = f / 2; uint2 z;
            z.x = values<VB>((__byte_perm(y[0], y[1], byte | (byte + 4) << 8) & 0x00ff00ffu) | 0x64006400u, scale[0]);
            z.y = values<VB>((__byte_perm(y[2], y[3], byte | (byte + 4) << 8) & 0x00ff00ffu) | 0x64006400u, scale[1]);
            ((uint2*) &tile.step[c].v[g * 4 + f / 2][lane])[f % 2] = z;
        }
    }
}
#else
// FP16 paged cache (pages, PAGE, NKV, HD) -> Tile[batch][K/V head][tile] in exact MMA operand order
extern "C" __global__ void __launch_bounds__(UW * 32) paged_attn_pack_fp16
(
    Tile* __restrict__ tiles, const u16* __restrict__ k_cache, const u16* __restrict__ v_cache,
    const int* __restrict__ block_table, const void*, const void*,
    const int* __restrict__ cache_seqlens, int pages_per_seq, int window_start, int q_len
)
{
    const int batch = blockIdx.z;
    const int past = cache_seqlens[batch];
    const int total_b = past + q_len;
    const int token = window_start + blockIdx.x * TILE;
    if (token >= total_b) return;
    if constexpr (WINDOW_LEFT >= 0)
        if (token + TILE <= past - WINDOW_LEFT) return;

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, lq = lane % 4, ln = lane / 4;
    const size_t page_row = (size_t) block_table[(size_t) batch * pages_per_seq + token / PAGE] * PAGE + token % PAGE;
    const size_t row_stride = (size_t) NKV * HD;
    const size_t head_off = (size_t) blockIdx.y * HD;
    Tile& tile = tiles[((size_t) batch * NKV + blockIdx.y) * gridDim.x + blockIdx.x];

    for (int w = warp; w < TILE / 8 * GQ; w += UW)      // K: 8 tokens (n), quarter of the groups (g)
    {
        const int n = w / GQ, g = w % GQ, t = n * 8 + ln, group = lq * GQ + g;
        const bool ok = (token + t) < total_b;
        u16 x[32];
        if (ok)
        {
            const uint4* src = reinterpret_cast<const uint4*>(k_cache + (page_row + t) * row_stride + head_off + group * 32);
            uint4* dst = reinterpret_cast<uint4*>(x);
            UNROLL for (int i = 0; i < 4; ++i) dst[i] = src[i];
        }
        else
        {
            UNROLL for (int i = 0; i < 32; ++i) x[i] = 0u;
        }
        UNROLL for (int b = 0; b < 4; ++b) UNROLL for (int odd = 0; odd < 2; ++odd)
        {
            const u16* y = x + b * 8 + odd;
            ((uint2*) &tile.step[n / 2].k[g * 8 + b * 2 + odd][lane])[n % 2] =
                make_uint2(pack_u16(y[0], y[2]), pack_u16(y[4], y[6]));
        }
    }
    for (int w = warp; w < TILE / 16 * (G / 2); w += UW)      // V: 16 tokens (c), two groups (g)
    {
        const int c = w / (G / 2), g = w % (G / 2), group = g * 2 + ln / 4, o = ln % 4;
        const int dim_base = group * 32 + o * 8;
        u16 v0[8], v1[8], v2[8], v3[8];
        auto load_v8 = [&](u16 (&dst)[8], int t)
        {
            if (token + t < total_b)
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(v_cache + (page_row + t) * row_stride + head_off + dim_base);
            else
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        };
        load_v8(v0, c * 16 + lq * 2 + 0);
        load_v8(v1, c * 16 + lq * 2 + 1);
        load_v8(v2, c * 16 + lq * 2 + 8);
        load_v8(v3, c * 16 + lq * 2 + 9);
        UNROLL for (int f = 0; f < 8; ++f)
        {
            uint2 z = make_uint2(pack_u16(v0[f], v1[f]), pack_u16(v2[f], v3[f]));
            ((uint2*) &tile.step[c].v[g * 4 + f / 2][lane])[f % 2] = z;
        }
    }
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define USE_TMA 1
#else
#define USE_TMA 0
#endif

#if USE_TMA
struct alignas(128) Shared {
    Tile tile[STAGES];
    #if HD == 512
    float xchg[2][GROUPS][2][32][8];                    // double-buffered half-K score exchange per warp pair
    #endif
    unsigned long long landed[STAGES], free[STAGES];
};
#else
struct alignas(128) Shared {
    Tile tile[STAGES];
    #if HD == 512
    float xchg[2][GROUPS][2][32][8];
    #endif
};
#endif
extern __shared__ char shared_memory[];

FI u32 offset(const void* p) { return (u32) __cvta_generic_to_shared(p); }
#if USE_TMA
FI void init(unsigned long long* signal, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(offset(signal)), "r"(count) : "memory"); }
FI void arrive(unsigned long long* signal) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(offset(signal)) : "memory"); }
FI void expect(unsigned long long* signal, int bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(offset(signal)), "r"(bytes) : "memory"); }
FI void bulk(void* to, const void* from, int bytes, unsigned long long* signal)
{
    // Not shared::cluster: for an address that might be another block's, the compiler adds a system call, and the driver a stack of gigabytes for it
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(offset(to)), "l"(from), "r"(bytes), "r"(offset(signal)) : "memory");
}
FI void wait(unsigned long long* signal, int phase)
{
    u32 done;
    do asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(offset(signal)), "r"(phase & 1) : "memory"); while (!done);
}
#else
FI void cp_async16(void* dst, const void* src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(offset(dst)), "l"(src) : "memory");
}
FI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> FI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
#endif

extern "C" __global__ void __launch_bounds__(WARPS * 32) paged_attn_tiles
(
    const u16* __restrict__ q, const Tile* __restrict__ tiles,
    const int* __restrict__ cache_seqlens, float* __restrict__ partial_o, float* __restrict__ partial_ml,
    int num_splits, int q_len, int window_start, int window_tiles
)
{
    Shared& sm = *(Shared*) shared_memory;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, lq = lane % 4, ln = lane / 4;
    // Later queries, which see more tokens, first
    const int block = gridDim.x - 1 - blockIdx.x, head = blockIdx.y % (NKV * GROUP), batch = blockIdx.y / (NKV * GROUP), split = blockIdx.z, kv_head = head / GROUP;
    const int first = block * ROWS, past = cache_seqlens[batch];
    const int max_tok_abs = CAUSAL ? (past + min(first + ROWS, q_len)) : (past + q_len);
    const int vis_hi = min(max_tok_abs - window_start, window_tiles * TILE);
    int win_lo = 0;
    if constexpr (WINDOW_LEFT >= 0)
    {
        const int lo_abs = max(past + first - WINDOW_LEFT, 0);
        if (lo_abs > window_start)
            win_lo = ((lo_abs - window_start) / TILE) * TILE;
    }
    const int span = vis_hi - win_lo;
    const int split_len = span > 0 ? (((span + num_splits - 1) / num_splits + TILE - 1) / TILE * TILE) : 0;
    const int start = win_lo + split * split_len;
    const int count = (span > 0 && start < vis_hi) ? ((min(split_len, vis_hi - start) + TILE - 1) / TILE) : 0;
    const size_t slot = (((size_t) block * gridDim.y + blockIdx.y) * num_splits + split) * ROWS;
    if (count <= 0)
    {
        if (!window_start) for (int r = tid; r < ROWS; r += WARPS * 32) { partial_ml[(slot + r) * 2] = __int_as_float(0xff800000); partial_ml[(slot + r) * 2 + 1] = 0.0f; }
        return;
    }

    // The warp's (or warp pair's, for HD=512) RW rows of q, rotated if QUANT (H32) or raw fp16 if !QUANT, as mma operands
    const int grp = warp / DV_SPLIT;
    const int half = warp % DV_SPLIT;
    const int g_base = half * GQ_W;
    const int k_base = half * KS_W;
    const int f_base = half * VS_W;
    const int row0 = first + grp * RW;
    uint4 qa[RT][KS_W];
    UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int v = 0; v < 2; ++v) UNROLL for (int g = 0; g < GQ_W; ++g)
    {
        const int gg = g_base + g;
        const int row = row0 + t * 16 + ln + v * 8;
        const u16* p = q + ((size_t) (batch * q_len + row) * (NKV * GROUP) + head) * HD + (lq * GQ + gg) * 32;
        if constexpr (QUANT)
        {
            float x[32];
            UNROLL for (int i = 0; i < 32; ++i) x[i] = row < q_len ? from_half(p[i]) : 0.0f;
            UNROLL for (int h = 1; h < 32; h *= 2) UNROLL for (int i = 0; i < 32; ++i) if (!(i & h)) { const float a = x[i], b = x[i + h]; x[i] = a + b; x[i + h] = a - b; }
            UNROLL for (int b = 0; b < 4; ++b) UNROLL for (int odd = 0; odd < 2; ++odd)
            {
                const float c = 0.17677669529663687f, *y = x + b * 8 + odd; const u32 lo = pack2(y[0] * c, y[2] * c), hi = pack2(y[4] * c, y[6] * c); uint4& a = qa[t][g * 8 + b * 2 + odd];
                if (v) { a.y = lo; a.w = hi; } else { a.x = lo; a.z = hi; }
            }
        }
        else
        {
            u16 x[32];
            if (row < q_len)
            {
                const uint4* src = reinterpret_cast<const uint4*>(p);
                uint4* dst = reinterpret_cast<uint4*>(x);
                UNROLL for (int i = 0; i < 4; ++i) dst[i] = src[i];
            }
            else
            {
                UNROLL for (int i = 0; i < 32; ++i) x[i] = 0u;
            }
            UNROLL for (int b = 0; b < 4; ++b) UNROLL for (int odd = 0; odd < 2; ++odd)
            {
                const u16* y = x + b * 8 + odd; const u32 lo = pack_u16(y[0], y[2]), hi = pack_u16(y[4], y[6]); uint4& a = qa[t][g * 8 + b * 2 + odd];
                if (v) { a.y = lo; a.w = hi; } else { a.x = lo; a.z = hi; }
            }
        }
    }

    // Running maximum, sum of weights, and output accumulators: zero, or carry over from a non-empty previous window
    float acc[RT][VS_W][4], top[RT][2], l[RT][2];
    auto partial = [&](int t, int v) { return slot + grp * RW + t * 16 + ln + v * 8; };
    auto dim = [&](int f, int i) { const int n = lq * 2 + i; return (f / 8 * 2 + n / 4) * 32 + n % 4 * 8 + f % 8; };
    constexpr float K_UNIT = UNIT<KB>;
    constexpr float V_UNIT = UNIT<VB>;
    UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int v = 0; v < 2; ++v)
    {
        const size_t r = partial(t, v);
        const float prev_m = window_start ? partial_ml[r * 2] : NONE;
        const bool has_prev = window_start && (prev_m > NONE);
        top[t][v] = has_prev ? prev_m : NONE;
        l[t][v] = (has_prev && lq == 0) ? partial_ml[r * 2 + 1] : 0.0f;
        UNROLL for (int f = 0; f < VS_W; ++f) UNROLL for (int i = 0; i < 2; ++i)
            acc[t][f][v * 2 + i] = has_prev ? partial_o[r * HD + dim(f_base + f, i)] * (1.0f / V_UNIT) : 0.0f;
    }

    const float scale_mul = (float) (SCALE) * K_UNIT;
    const float to_log2 = scale_mul * LOG2E;
    const Tile* from = tiles + ((size_t) batch * NKV + kv_head) * window_tiles + start / TILE;

    auto compute_step = [&](const Step& step, int token, int step_idx)
    {
        float s[RT][2][4];                          // rows 16 t + ln + 8 (i / 2), tokens 8 h + 2 lq + i % 2
        UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int i = 0; i < 4; ++i) s[t][h][i] = 0;
        UNROLL for (int k = 0; k < KS_W; ++k)
        {
            const uint4 x = step.k[k_base + k][lane]; const u32 b[4] = { x.x, x.y, x.z, x.w };
            UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int h = 0; h < 2; ++h) mma(s[t][h], qa[t][k], b + h * 2);
        }
        #if HD == 512
        {
            const int ph = step_idx & 1;
            float4* own = reinterpret_cast<float4*>(sm.xchg[ph][grp][half][lane]);
            own[0] = make_float4(s[0][0][0], s[0][0][1], s[0][0][2], s[0][0][3]);
            own[1] = make_float4(s[0][1][0], s[0][1][1], s[0][1][2], s[0][1][3]);
            asm volatile("bar.sync %0, 64;" :: "r"(grp + 1) : "memory");
            const float4* par = reinterpret_cast<const float4*>(sm.xchg[ph][grp][1 - half][lane]);
            const float4 p0 = par[0], p1 = par[1];
            s[0][0][0] += p0.x; s[0][0][1] += p0.y; s[0][0][2] += p0.z; s[0][0][3] += p0.w;
            s[0][1][0] += p1.x; s[0][1][1] += p1.y; s[0][1][2] += p1.z; s[0][1][3] += p1.w;
        }
        #else
        (void) step_idx;
        #endif

        // Weights are held against the rows' running maxima, which move only when a score is more than 2^8 above
        bool over = false;
        const bool hi_edge = CAUSAL ? (token + 16 > past + row0 + 1) : (token + 16 > past + q_len);
        const bool lo_edge = (WINDOW_LEFT >= 0) && (token < past + row0 + RW - 1 - WINDOW_LEFT);
        const bool edge = hi_edge || lo_edge;

        UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int i = 0; i < 4; ++i)
        {
            const int row = row0 + t * 16 + ln + (i >> 1) * 8;
            const int tok = token + h * 8 + lq * 2 + (i & 1);
            float sc = score_to_log2(s[t][h][i], scale_mul, to_log2);
            if (row >= q_len)
            {
                sc = NONE;
            }
            else if (edge)
            {
                const int hi_lim = CAUSAL ? (past + row) : (past + q_len - 1);
                bool masked = tok > hi_lim;
                if constexpr (WINDOW_LEFT >= 0)
                    masked |= (tok < past + row - WINDOW_LEFT);
                if (masked) sc = NONE;
            }
            s[t][h][i] = sc;
            if (row < q_len) over |= (sc - top[t][i >> 1] > 8.0f);
        }
        if (__any_sync(~0u, over))
            UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int v = 0; v < 2; ++v)
            {
                float x = fmaxf(top[t][v], fmaxf(fmaxf(s[t][0][v * 2], s[t][0][v * 2 + 1]), fmaxf(s[t][1][v * 2], s[t][1][v * 2 + 1])));
                x = fmaxf(x, __shfl_xor_sync(~0u, x, 1)); x = fmaxf(x, __shfl_xor_sync(~0u, x, 2));
                const float a = ex2(top[t][v] - x); top[t][v] = x; l[t][v] *= a;
                UNROLL for (int f = 0; f < VS_W; ++f) { acc[t][f][v * 2] *= a; acc[t][f][v * 2 + 1] *= a; }
            }
        uint4 p[RT];
        UNROLL for (int t = 0; t < RT; ++t)
        {
            u32 y[4];
            UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int v = 0; v < 2; ++v)
            {
                const float a = ex2(s[t][h][v * 2] - top[t][v]), b = ex2(s[t][h][v * 2 + 1] - top[t][v]);
                l[t][v] += a + b; y[h * 2 + v] = pack2(a, b);
            }
            p[t] = make_uint4(y[0], y[1], y[2], y[3]);
        }
        UNROLL for (int f = 0; f < VS_W; f += 2)
        {
            const uint4 x = step.v[(f_base + f) / 2][lane]; const u32 b[4] = { x.x, x.y, x.z, x.w };
            UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int i = 0; i < 2; ++i) mma(acc[t][f + i], p[t], b + i * 2);
        }
    };

#if USE_TMA
    if (tid < STAGES) { init(&sm.landed[tid], 1); init(&sm.free[tid], WARPS); }
    __syncthreads();
    auto fetch = [&](int n) { if (n < count) { expect(&sm.landed[n % STAGES], sizeof(Tile)); bulk(&sm.tile[n % STAGES], from + n, sizeof(Tile), &sm.landed[n % STAGES]); } };
    if (tid == 0) UNROLL for (int n = 0; n < STAGES; ++n) fetch(n);
    for (int n = 0; n < count; ++n)
    {
        wait(&sm.landed[n % STAGES], n / STAGES);
        UNROLL for (int c = 0; c < TILE / 16; ++c)
        {
            // The buffer of the last tile is refilled halfway through this one, when everybody is likely to be done with it
            if (c == TILE / 32 && tid == 0 && n) { wait(&sm.free[(n - 1) % STAGES], (n - 1) / STAGES); fetch(n - 1 + STAGES); }
            compute_step(sm.tile[n % STAGES].step[c], window_start + start + n * TILE + c * 16, n * (TILE / 16) + c);
        }
        __threadfence_block();          // or the signal overtakes the warp's last reads of the tile, and the refill them
        if (lane == 0) arrive(&sm.free[n % STAGES]);
    }
#else
    constexpr int TILE_I4 = sizeof(Tile) / 16;
    constexpr int THREADS = WARPS * 32;
    static_assert(TILE_I4 % THREADS == 0, "paged_attn_tiles: tile size alignment");
    auto fetch_cp = [&](int n)
    {
        if (n < count)
        {
            const uint4* src = reinterpret_cast<const uint4*>(from + n);
            uint4* dst = reinterpret_cast<uint4*>(&sm.tile[n % STAGES]);
            UNROLL for (int i = tid; i < TILE_I4; i += THREADS)
                cp_async16(dst + i, src + i);
        }
        cp_commit();
    };
    UNROLL for (int i = 0; i < STAGES - 1; ++i) fetch_cp(i);
    for (int n = 0; n < count; ++n)
    {
        cp_wait<STAGES - 2>();
        __syncthreads();
        fetch_cp(n + STAGES - 1);
        UNROLL for (int c = 0; c < TILE / 16; ++c)
            compute_step(sm.tile[n % STAGES].step[c], window_start + start + n * TILE + c * 16, n * (TILE / 16) + c);
    }
    cp_wait<0>();
#endif

    UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int v = 0; v < 2; ++v)
    {
        const size_t r = partial(t, v);
        if (half == 0)
        {
            float x = l[t][v]; x += __shfl_xor_sync(~0u, x, 1); x += __shfl_xor_sync(~0u, x, 2);
            if (lq == 0) { partial_ml[r * 2] = top[t][v] == NONE ? __int_as_float(0xff800000) : top[t][v]; partial_ml[r * 2 + 1] = x; }
        }
        UNROLL for (int f = 0; f < VS_W; ++f) UNROLL for (int i = 0; i < 2; ++i) partial_o[r * HD + dim(f_base + f, i)] = acc[t][f][v * 2 + i] * V_UNIT;
    }
}
