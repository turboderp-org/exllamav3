// Decode attention over a quantized K/V cache on CUDA tensor cores (sm_80+, mma.sync m16n8k16):
// the split kernel of Flash-Decoding, launched by BC_Attention and eager paged_attn_triton_decode
// in place of the Triton split kernel and writing the same partials (o, m, l), which the Triton
// combine kernel merges (handling static sinks, asymmetric V_DIM, and fused output gates).
//
// K and V go from the cache to registers and never touch shared memory, which holds q and the
// weights. Each of the 4 warps owns 16 of a tile's 64 tokens for q @ K^T and HD / 4 dims for
// p @ V. Sums are fp32 throughout. Supports compile-time CAUSAL, WINDOW_LEFT (with split clamping),
// and SOFTCAP flags.

#include "paged_attn_common.cuh"

constexpr int WARPS = 4, TILE = 64;                     // tokens per tile (divides PAGE=256)
constexpr int RT = ROWS / 16, F = HD / 32;              // 16-row mma tiles; 8-dim fragments per warp
static_assert(HD == 128 || HD == 256, "paged_attn_quant: head_dim must be 128 or 256");
static_assert(ROWS % 16 == 0 && ROWS <= WARPS * 32, "paged_attn_quant: invalid ROWS");
static_assert(KB >= 2 && KB <= 8 && VB >= 2 && VB <= 8, "paged_attn_quant: bits must be 2..8");

// A whole group, in the widest loads its alignment allows: the fewer, the less they crowd the port shared with shared memory
template <int B> FI void load_words(u32 (&w)[B], const u32* p)
{
    if constexpr (B % 4 == 0) UNROLL for (int i = 0; i < B; i += 4) { const uint4 x = *(const uint4*) (p + i); w[i] = x.x; w[i + 1] = x.y; w[i + 2] = x.z; w[i + 3] = x.w; }
    else if constexpr (B % 2 == 0) UNROLL for (int i = 0; i < B; i += 2) { const uint2 x = *(const uint2*) (p + i); w[i] = x.x; w[i + 1] = x.y; }
    else UNROLL for (int i = 0; i < B; ++i) w[i] = p[i];
}

struct Shared
{
    uint4 q[RT][HD / 16][32];       // q as the mma operand of each lane
    uint4 p[2][RT][WARPS][32];      // weights of the current and the previous tile, the same way
    float2 top[RT][8];              // running maximum of rows 16 t + i and 16 t + i + 8
    int seen[ROWS];                 // tokens before this one are visible to the row (upper bound, exclusive)
    int over[2];                    // the last tile, even and odd, with a score too far above a running maximum
};
extern __shared__ char shared_memory[];

extern "C" __global__ void __launch_bounds__(WARPS * 32) paged_attn_quant
(
    const u16* __restrict__ q, const u32* __restrict__ k_cache, const u32* __restrict__ v_cache, const int* __restrict__ block_table,
    const int* __restrict__ cache_seqlens, void*, float* __restrict__ partial_o, float* __restrict__ partial_ml,
    const u16* __restrict__ k_scales, const u16* __restrict__ v_scales, const void*,
    int split_len, int pages_per_seq, int num_splits, const void*
)
{
    Shared& sm = *(Shared*) shared_memory;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, lq = lane % 4, ln = lane / 4, o = ln % 4;

    // The program's rows: row r is query (first + r) % QL of head (first + r) / QL of the K/V head
    const int blocks = (QL * GROUP + ROWS - 1) / ROWS, split = blockIdx.y, bk = blockIdx.x / blocks, first = blockIdx.x % blocks * ROWS;
    const int batch = bk / NKV, kv_head = bk % NKV, rows = min(ROWS, QL * GROUP - first);
    const int last_query = CAUSAL ? (rows + first % QL > QL ? QL - 1 : (first + rows - 1) % QL) : (QL - 1);
    const size_t program = blockIdx.x;
    if (split >= num_splits) return;

    const int past = cache_seqlens[batch], visible = past + last_query + 1;
    int start, end;
    if constexpr (WINDOW_LEFT >= 0)
    {
        // Distribute splits across the active sliding window [w_lo, visible) instead of [0, visible)
        int w_lo = max(past - WINDOW_LEFT, 0);
        w_lo = (w_lo / TILE) * TILE;
        const int span = max(visible - w_lo, 0);
        const int w_span = ((span + num_splits - 1) / num_splits + TILE - 1) / TILE * TILE;
        start = w_lo + split * w_span;
        end = min(start + w_span, visible);
    }
    else
    {
        start = split * split_len;
        end = min(start + split_len, visible);
    }

    const size_t slot = (program * num_splits + split) * ROWS;
    if (start >= end)
    {
        if (tid < ROWS) { partial_ml[(slot + tid) * 2] = __int_as_float(0xff800000); partial_ml[(slot + tid) * 2 + 1] = 0.0f; }
        return;
    }

    // q, rotated like the cache (a normalized Hadamard transform of every 32 values), in the lanes' order
    for (int task = tid; task < ROWS * G; task += WARPS * 32)
    {
        const int r = task / G, g = task % G, row = first + r;
        float x[32];
        UNROLL for (int i = 0; i < 32; ++i) x[i] = r < rows ? from_half(q[((size_t) (batch * QL + row % QL) * (NKV * GROUP) + kv_head * GROUP + row / QL) * HD + g * 32 + i]) : 0.0f;
        UNROLL for (int h = 1; h < 32; h *= 2) UNROLL for (int i = 0; i < 32; ++i) if (!(i & h)) { const float a = x[i], b = x[i + h]; x[i] = a + b; x[i + h] = a - b; }
        // Operand (group g / 4, block b, odd) of lane quarter g % 4: values odd, odd + 2, then odd + 4, odd + 6
        UNROLL for (int b = 0; b < 4; ++b) UNROLL for (int odd = 0; odd < 2; ++odd) UNROLL for (int half = 0; half < 2; ++half)
        {
            const float c = 0.17677669529663687f, *v = x + b * 8 + odd + half * 4;
            ((u32*) &sm.q[r / 16][g / 4 * 8 + b * 2 + odd][(r % 8) * 4 + g % 4])[half * 2 + r % 16 / 8] = pack2(v[0] * c, v[2] * c);
        }
    }
    if (tid < ROWS)
    {
        if constexpr (CAUSAL) sm.seen[tid] = tid < rows ? min(past + (first + tid) % QL + 1, end) : 0;
        else                  sm.seen[tid] = tid < rows ? end : 0;
    }
    if (tid < RT * 8) sm.top[tid / 8][tid % 8] = make_float2(NONE, NONE);
    if (tid < 2) sm.over[tid] = -1;
    __syncthreads();

    float l[RT][2], acc[RT][F][4];                      // the warp's share of the sums of weights; the output, rows of lane l by dims ln
    UNROLL for (int t = 0; t < RT; ++t)
    {
        l[t][0] = l[t][1] = 0;
        UNROLL for (int f = 0; f < F; ++f) UNROLL for (int i = 0; i < 4; ++i) acc[t][f][i] = 0;
    }

    // Loads are issued ahead of their use: K of the next tile before p @ V, V two sets of 16 tokens early
    u32 k_words[2][GQ][KB], k_scale[2][GQ];             // tokens ln and ln + 8 of the warp's 16, all planes
    Planes<VB> v_words[4][4]; u32 v_scale[4][2];        // of every 16 tokens 2 lq, + 1, + 8, + 9, block o
    const int v_group = F == 8 ? warp * 2 + ln / 4 : warp;
    const int k_at = (warp * 16 + ln) * W + kv_head * G + lq, v_at = lq * 2 * W + kv_head * G + v_group;
    auto page_row = [&](int token) { return (size_t) block_table[batch * pages_per_seq + token / PAGE] * PAGE + token % PAGE; };
    auto fetch_k = [&](size_t row)
    {
        const u32* p = k_cache + k_at * KB + row * (W * KB); const u16* ps = k_scales + k_at + row * W;
        UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int g = 0; g < GQ; ++g)
        {
            load_words(k_words[h][g], p + (h * 8 * W + g * 4) * KB);
            k_scale[h][g] = ps[h * 8 * W + g * 4] * 0x10001u;
        }
    };
    auto fetch_v = [&](size_t row, int c)
    {
        const u32* p = v_cache + v_at * VB + row * (W * VB) + c * 16 * W * VB; const u16* ps = v_scales + v_at + row * W + c * 16 * W;
        UNROLL for (int i = 0; i < 4; ++i) { const int d = (i % 2 + i / 2 * 8) * W * VB; v_words[c][i].load(p + d, p + o / 2 + d, p + plane4<VB>(o) + d); }
        UNROLL for (int i = 0; i < 2; ++i) v_scale[c][i] = ps[i * 8 * W] | (u32) ps[(i * 8 + 1) * W] << 16;
    };

    const float scale_mul = (float) (SCALE) * UNIT<KB>;
    const float to_log2 = scale_mul * LOG2E;
    size_t row = page_row(start);
    fetch_k(row);
    for (int tile = start, n = 0; tile < end; tile += TILE, ++n)
    {
        // Scores s[t][h][i]: row 16 t + ln + 8 (i / 2), token 16 warp + 8 h + 2 lq + i % 2 of the tile
        float s[RT][2][4];
        UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int i = 0; i < 4; ++i) s[t][h][i] = 0;
        fetch_v(row, 0); fetch_v(row, 1);
        UNROLL for (int g = 0; g < GQ; ++g) UNROLL for (int b = 0; b < 4; ++b) UNROLL for (int odd = 0; odd < 2; ++odd)
        {
            u32 k[2][2];
            UNROLL for (int h = 0; h < 2; ++h)
            {
                const u32* w = k_words[h][g]; Planes<KB> p; p.load(w, w + b / 2, w + plane4<KB>(b));
                const u32 x = p.bytes(b, odd);
                UNROLL for (int i = 0; i < 2; ++i) k[h][i] = values<KB>(__byte_perm(x, 0x64646464u, i ? 0x4342 : 0x4140), k_scale[h][g]);
            }
            UNROLL for (int t = 0; t < RT; ++t) { const uint4 a = sm.q[t][g * 8 + b * 2 + odd][lane]; mma(s[t][0], a, k[0]); mma(s[t][1], a, k[1]); }
        }
        const size_t next = tile + TILE < end ? page_row(tile + TILE) : row;
        if (tile + TILE < end) fetch_k(next);

        // Weights are held against each row's running maximum, which only moves when a score is more than 2^8 above it: rare after the first tiles
        auto hidden = [&](int t, int h, int i)
        {
            const int r_idx = t * 16 + ln + (i >> 1) * 8;
            const int tok = tile + warp * 16 + h * 8 + lq * 2 + (i & 1);
            if (tok >= sm.seen[r_idx]) return true;
            if constexpr (WINDOW_LEFT >= 0)
                if (tok < past + (first + r_idx) % QL - WINDOW_LEFT) return true;
            return false;
        };
        const bool hi_edge = CAUSAL ? (tile + TILE > past + 1) : (tile + TILE > end);
        const bool lo_edge = (WINDOW_LEFT >= 0) && (tile < past + (QL - 1) - WINDOW_LEFT);
        const bool edge = hi_edge || lo_edge;

        auto weights = [&]()
        {
            bool over = false;
            UNROLL for (int t = 0; t < RT; ++t)
            {
                const float2 top = sm.top[t][ln]; u32 p[2][2];
                UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int v = 0; v < 2; ++v)
                {
                    const int r_idx = t * 16 + ln + v * 8;
                    const bool valid_r = r_idx < rows;
                    float x[2];
                    UNROLL for (int i = 0; i < 2; ++i)
                    {
                        float d = score_to_log2(s[t][h][v * 2 + i], scale_mul, to_log2) - (v ? top.y : top.x);
                        if (!valid_r || (edge && hidden(t, h, v * 2 + i))) d = NONE;
                        else over |= d > 8.0f;
                        x[i] = ex2(d);
                    }
                    p[h][v] = pack2(x[0], x[1]);
                }
                sm.p[n % 2][t][warp][lane] = make_uint4(p[0][0], p[0][1], p[1][0], p[1][1]);
            }
            return over;
        };
        if (weights()) sm.over[n % 2] = n;
        __syncthreads();
        if (sm.over[n % 2] == n)
        {
            float* most = (float*) sm.p[n % 2]; float2 now[RT];
            UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int v = 0; v < 2; ++v)
            {
                float x = NONE;
                UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int i = v * 2; i < v * 2 + 2; ++i)
                    if (!hidden(t, h, i)) x = fmaxf(x, score_to_log2(s[t][h][i], scale_mul, to_log2));
                x = fmaxf(x, __shfl_xor_sync(~0u, x, 1)); x = fmaxf(x, __shfl_xor_sync(~0u, x, 2));
                if (lq == 0) most[warp * ROWS + t * 16 + ln + v * 8] = x;
            }
            __syncthreads();
            UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int v = 0; v < 2; ++v)
            {
                const float old = v ? sm.top[t][ln].y : sm.top[t][ln].x; float x = old;
                for (int w = 0; w < WARPS; ++w) x = fmaxf(x, most[w * ROWS + t * 16 + ln + v * 8]);
                const float a = ex2(old - x); (v ? now[t].y : now[t].x) = x;
                l[t][v] *= a; UNROLL for (int f = 0; f < F; ++f) { acc[t][f][v * 2] *= a; acc[t][f][v * 2 + 1] *= a; }
            }
            __syncthreads();
            if (warp == 0 && lq == 0) UNROLL for (int t = 0; t < RT; ++t) sm.top[t][ln] = now[t];
            __syncthreads();
            weights();
            __syncthreads();
        }

        // acc[t][f][i]: row 16 t + ln + 8 (i / 2), dim 2 lq + i % 2 of the warp's 8-dim fragment f, whose dims are those V lanes 4 (2 lq + i % 2) hold
        UNROLL for (int c = 0; c < 4; ++c)
        {
            if (c < 2) fetch_v(row, c + 2);
            uint4 p[RT]; UNROLL for (int t = 0; t < RT; ++t) p[t] = sm.p[n % 2][t][c][lane];
            if (c == warp) UNROLL for (int t = 0; t < RT; ++t) { l[t][0] += sum2(p[t].x) + sum2(p[t].z); l[t][1] += sum2(p[t].y) + sum2(p[t].w); }
            u32 x[F / 4][4];
            UNROLL for (int d = 0; d < F / 4; ++d) UNROLL for (int i = 0; i < 4; ++i) x[d][i] = v_words[c][i].bytes(o, F == 8 ? d : ln / 4);
            UNROLL for (int f = 0; f < F; ++f)
            {
                const u32* y = x[f % (F / 4)]; const int byte = f / (F / 4); u32 v[2];
                UNROLL for (int i = 0; i < 2; ++i) v[i] = values<VB>((__byte_perm(y[i * 2], y[i * 2 + 1], byte | (byte + 4) << 8) & 0x00ff00ffu) | 0x64006400u, v_scale[c][i]);
                UNROLL for (int t = 0; t < RT; ++t) mma(acc[t][f], p[t], v);
            }
        }
        row = next;
    }

    __syncthreads();
    float* sums = (float*) sm.q;
    UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int v = 0; v < 2; ++v)
    {
        float x = l[t][v]; x += __shfl_xor_sync(~0u, x, 1); x += __shfl_xor_sync(~0u, x, 2);
        if (lq == 0) sums[warp * ROWS + t * 16 + ln + v * 8] = x;
    }
    __syncthreads();
    UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int v = 0; v < 2; ++v)
    {
        const int r = t * 16 + ln + v * 8;
        if (warp == 0 && lq == 0)
        {
            const float top = v ? sm.top[t][ln].y : sm.top[t][ln].x;
            partial_ml[(slot + r) * 2] = top == NONE ? __int_as_float(0xff800000) : top;
            partial_ml[(slot + r) * 2 + 1] = sums[r] + sums[ROWS + r] + sums[ROWS * 2 + r] + sums[ROWS * 3 + r];
        }
        UNROLL for (int f = 0; f < F; ++f) UNROLL for (int i = 0; i < 2; ++i)
        {
            const int n = lq * 2 + i, at = F == 8 ? (warp * 2 + n / 4) * 32 + f : warp * 32 + f * 2 + n / 4;
            partial_o[(slot + r) * HD + at + n % 4 * 8] = acc[t][f][v * 2 + i] * UNIT<VB>;
        }
    }
}
