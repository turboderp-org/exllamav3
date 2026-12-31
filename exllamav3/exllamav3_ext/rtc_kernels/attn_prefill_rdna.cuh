// Prefill attention over a quantized (KB/VB in 2..8) or FP16 (KB=0, VB=0) K/V cache for AMD
// RDNA3 (gfx11) and RDNA4 (gfx12, wave32), in three kernels compiled per shape via hipRTC:
//   1. paged_attn_unpack (quantized) or paged_attn_pack_fp16 (FP16) turns a window of the cache
//      into fp16 steps of 16 tokens in exact v_wmma operand layout.
//   2. paged_attn_rotate rotates (if quantized) and scales q into v_wmma B-operand layout.
//   3. paged_attn_tiles attends to the window, carrying fp32 partials (o, m, l) across windows;
//      the Triton combine kernel merges splits (and applies static sinks / H32 inverse).
//
// Shape / feature macros:
//   HD (128 or 256), NKV, GROUP, KB (0 or 2..8), VB (0 or 2..8), SCALE,
//   CAUSAL (0 or 1), WINDOW_LEFT (-1 or >= 0), SOFTCAP (0.0f or > 0.0f).

typedef unsigned int u32;
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef float f8 __attribute__((ext_vector_type(8)));
#define FI __device__ __forceinline__
#define UNROLL _Pragma("unroll")
#define IN_ORDER asm volatile("" ::: "memory")

#ifndef CAUSAL
#define CAUSAL 1
#endif
#ifndef WINDOW_LEFT
#define WINDOW_LEFT -1
#endif
#ifndef SOFTCAP
#define SOFTCAP 0.0f
#endif

#if defined(__GFX12__)
#define RDNA_GFX12 1
#define WMMA __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12
#else
#define RDNA_GFX12 0
#define WMMA __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
#endif

constexpr bool QUANT = (KB > 0 && VB > 0);
static_assert((KB == 0 && VB == 0) || (KB >= 2 && KB <= 8 && VB >= 2 && VB <= 8), "invalid KB/VB");
static_assert(HD == 128 || HD == 256, "head dim 128 or 256");

constexpr int PAGE = 256, G = HD / 32, W = NKV * G;
constexpr int WAVES = 8, ROWS = WAVES * 16, D = HD / 16;
constexpr float NONE = -1e30f;
constexpr float LOG2E = 1.4426950408889634f;

#if RDNA_GFX12
struct Step { h8 k[D][32], v[D][32]; };                 // 16 tokens: K as A operand, V as B operand
struct Rows { h8 q[D][32]; };                           // 16 rows of a head as B operand
#else
// Exact same byte size as gfx12: 16 lanes x 16 halfs per step/row-tile
struct Step { h16 k[D][16], v[D][16]; };
struct Rows { h16 q[D][16]; };
#endif
constexpr int PIECES = 2 * D / WAVES;                   // h8 pieces of a step that each lane fetches

// Value j of a 32-value group of B words: the bit planes of B (8, 4, 2, 1), widest first, value j at bit j * width
template <int B> FI int raw(const u32* w, int j)
{
    int r = 0;
    UNROLL for (int b = 8; b; b >>= 1) if (B & b) { r = r << b | (w[j * b / 32] >> (j * b % 32) & ((1 << b) - 1)); w += b; }
    return r;
}
// x -> x @ H32, normalized
FI void rotate(float (&x)[32])
{
    UNROLL for (int h = 1; h < 32; h *= 2) UNROLL for (int i = 0; i < 32; ++i) if (!(i & h)) { const float a = x[i], b = x[i + h]; x[i] = a + b; x[i + h] = a - b; }
    UNROLL for (int i = 0; i < 32; ++i) x[i] *= 0.17677669529663687f;
}

FI float ex2(float x) { return __builtin_amdgcn_exp2f(x); }
FI float readlane(float x, int lane) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), lane)); }
FI float most(f8 x) { return fmaxf(fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])), fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7]))); }
FI float sum(h8 x)
{
    const h2 one = {1, 1}; float r = 0;
    UNROLL for (int i = 0; i < 8; i += 2) r = __builtin_amdgcn_fdot2(h2{x[i], x[i + 1]}, one, r, false);
    return r;
}
FI float fast_tanh(float u)
{
    const float a = u < 0.0f ? -u : u;
    const float e = ex2((-2.0f * LOG2E) * a);
    const float t = (1.0f - e) / (1.0f + e);
    return u < 0.0f ? -t : t;
}

#if (KB > 0 && VB > 0)
// steps[batch][K/V head][step]; a thread unpacks one group of one token, skipping out-of-range tiles
extern "C" __global__ __launch_bounds__(16 * G) void paged_attn_unpack
(
    Step* __restrict__ steps, const u32* __restrict__ k_cache, const u32* __restrict__ v_cache,
    const int* __restrict__ block_table, const _Float16* __restrict__ k_scales, const _Float16* __restrict__ v_scales,
    const int* __restrict__ cache_seqlens, int pages_per_seq, int window_start, int q_len
)
{
    const int batch = blockIdx.z;
    const int past = cache_seqlens[batch];
    const int total_b = past + q_len;
    const int base_tok = window_start + blockIdx.x * 16;
    if (base_tok >= total_b) return;
    if constexpr (WINDOW_LEFT >= 0)
        if (base_tok + 16 <= past - WINDOW_LEFT) return;

    const int t = threadIdx.x / G, g = threadIdx.x % G, token = base_tok + t;
    const bool ok = token < total_b;
    const size_t at = ((size_t) block_table[(size_t) batch * pages_per_seq + base_tok / PAGE] * PAGE + base_tok % PAGE + t) * W + blockIdx.y * G + g;
    Step& step = steps[((size_t) batch * NKV + blockIdx.y) * gridDim.x + blockIdx.x];
    u32 k[KB], v[VB];
    const float ks = ok ? (float) k_scales[at] : 0.0f;
    const float vs = ok ? (float) v_scales[at] : 0.0f;
    UNROLL for (int i = 0; i < KB; ++i) k[i] = ok ? k_cache[at * KB + i] : 0u;
    UNROLL for (int i = 0; i < VB; ++i) v[i] = ok ? v_cache[at * VB + i] : 0u;
    UNROLL for (int b = 0; b < 4; ++b)
    {
        h8 x;
        UNROLL for (int i = 0; i < 8; ++i) x[i] = ok ? (_Float16) ((raw<KB>(k, b * 8 + i) - (1 << (KB - 1)) + 0.5f) * ks) : (_Float16) 0.0f;
#if RDNA_GFX12
        step.k[g * 2 + b / 2][b % 2 * 16 + t] = x;
#else
        _Float16* dst = ((_Float16*) &step.k[g * 2 + b / 2][t]) + (b % 2) * 8;
        UNROLL for (int i = 0; i < 8; ++i) dst[i] = x[i];
#endif
    }
    UNROLL for (int i = 0; i < 32; ++i)
    {
        const _Float16 val = ok ? (_Float16) ((raw<VB>(v, i) - (1 << (VB - 1)) + 0.5f) * vs) : (_Float16) 0.0f;
#if RDNA_GFX12
        ((_Float16*) &step.v[g * 2 + i / 16][t / 8 * 16 + i % 16])[t % 8] = val;
#else
        ((_Float16*) &step.v[g * 2 + i / 16][i % 16])[t] = val;
#endif
    }
}
#else
// FP16 paged cache (pages, PAGE, NKV, HD) -> Step[batch][K/V head][step]
extern "C" __global__ __launch_bounds__(16 * G) void paged_attn_pack_fp16
(
    Step* __restrict__ steps, const _Float16* __restrict__ k_cache, const _Float16* __restrict__ v_cache,
    const int* __restrict__ block_table, const void*, const void*,
    const int* __restrict__ cache_seqlens, int pages_per_seq, int window_start, int q_len
)
{
    const int batch = blockIdx.z;
    const int past = cache_seqlens[batch];
    const int total_b = past + q_len;
    const int base_tok = window_start + blockIdx.x * 16;
    if (base_tok >= total_b) return;
    if constexpr (WINDOW_LEFT >= 0)
        if (base_tok + 16 <= past - WINDOW_LEFT) return;

    const int t = threadIdx.x / G, g = threadIdx.x % G, token = base_tok + t;
    const bool ok = token < total_b;
    const size_t row = (size_t) block_table[(size_t) batch * pages_per_seq + base_tok / PAGE] * PAGE + base_tok % PAGE + t;
    const size_t base_off = (row * NKV + blockIdx.y) * HD + g * 32;
    Step& step = steps[((size_t) batch * NKV + blockIdx.y) * gridDim.x + blockIdx.x];

    UNROLL for (int b = 0; b < 4; ++b)
    {
        h8 x;
        if (ok) x = *(const h8*) (k_cache + base_off + b * 8);
        else    UNROLL for (int i = 0; i < 8; ++i) x[i] = (_Float16) 0.0f;
#if RDNA_GFX12
        step.k[g * 2 + b / 2][b % 2 * 16 + t] = x;
#else
        _Float16* dst = ((_Float16*) &step.k[g * 2 + b / 2][t]) + (b % 2) * 8;
        UNROLL for (int i = 0; i < 8; ++i) dst[i] = x[i];
#endif
    }
    UNROLL for (int i = 0; i < 32; ++i)
    {
        const _Float16 val = ok ? v_cache[base_off + i] : (_Float16) 0.0f;
#if RDNA_GFX12
        ((_Float16*) &step.v[g * 2 + i / 16][t / 8 * 16 + i % 16])[t % 8] = val;
#else
        ((_Float16*) &step.v[g * 2 + i / 16][i % 16])[t] = val;
#endif
    }
}
#endif

// rows[batch * head][16 rows]: q rotated (if QUANT) and scaled into v_wmma B-operand layout
extern "C" __global__ __launch_bounds__(16 * G) void paged_attn_rotate(Rows* __restrict__ rows, const _Float16* __restrict__ q, int q_len)
{
    const int r = threadIdx.x / G, g = threadIdx.x % G, row = blockIdx.x * 16 + r; float x[32];
    const _Float16* p = q + ((size_t) (blockIdx.y / (NKV * GROUP) * q_len + row) * (NKV * GROUP) + blockIdx.y % (NKV * GROUP)) * HD + g * 32;
    UNROLL for (int i = 0; i < 32; ++i) x[i] = row < q_len ? (float) p[i] : 0.0f;
    if constexpr (QUANT) rotate(x);

    constexpr float K_INV = QUANT ? (1.0f / (float) (1 << (KB - 1))) : 1.0f;
    // When SOFTCAP > 0, keep scores in natural-log units so paged_attn_tiles can apply tanh before * LOG2E
    constexpr float Q_MUL = ((float)(SOFTCAP) > 0.0f) ? ((float)(SCALE) * K_INV) : ((float)(SCALE) * LOG2E * K_INV);

    Rows& to = rows[(size_t) blockIdx.y * gridDim.x + blockIdx.x];
    UNROLL for (int b = 0; b < 4; ++b)
    {
        h8 y; UNROLL for (int i = 0; i < 8; ++i) y[i] = (_Float16) (x[b * 8 + i] * Q_MUL);
#if RDNA_GFX12
        to.q[g * 2 + b / 2][b % 2 * 16 + r] = y;
#else
        _Float16* dst = ((_Float16*) &to.q[g * 2 + b / 2][r]) + (b % 2) * 8;
        UNROLL for (int i = 0; i < 8; ++i) dst[i] = y[i];
#endif
    }
}

extern "C" __global__ __launch_bounds__(WAVES * 32) void paged_attn_tiles
(
    const Rows* __restrict__ rows, const Step* __restrict__ steps, const int* __restrict__ cache_seqlens, float* __restrict__ partial_o, float* __restrict__ partial_ml,
    int num_splits, int q_len, int window_start, int window_steps
)
{
    __shared__ __attribute__((aligned(16))) Step buffer[2];
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32, l16 = lane % 16, hi = lane / 16;
    // Later queries, which see more tokens, first
    const int block = gridDim.x - 1 - blockIdx.x, head = blockIdx.y % (NKV * GROUP), batch = blockIdx.y / (NKV * GROUP), split = blockIdx.z;
    const int row0 = block * ROWS + wave * 16, past = cache_seqlens[batch];
    const int max_tok_abs = CAUSAL ? (past + min((block + 1) * ROWS, q_len)) : (past + q_len);
    const int vis_hi = min(max_tok_abs - window_start, window_steps * 16);
    int win_lo = 0;
    if constexpr (WINDOW_LEFT >= 0)
    {
        const int lo_abs = max(past + block * ROWS - WINDOW_LEFT, 0);
        if (lo_abs > window_start)
            win_lo = ((lo_abs - window_start) / 16) * 16;
    }
    const int span = vis_hi - win_lo;
    const int split_steps = span > 0 ? (((span + num_splits - 1) / num_splits + 15) / 16) : 0;
    const int start_step = win_lo / 16 + split * split_steps;
    const int end_step = (vis_hi + 15) / 16;
    const int count = (span > 0 && start_step < end_step) ? min(split_steps, end_step - start_step) : 0;

    const size_t slot = (((size_t) block * gridDim.y + blockIdx.y) * num_splits + split) * ROWS + wave * 16;
    float* const ml = partial_ml + (slot + l16) * 2;
#if RDNA_GFX12
    float* const sums = partial_o + (slot + hi * 8) * HD + l16;
#else
    float* const sums = partial_o + (slot + hi) * HD + l16;
#endif
    if (count <= 0)
    {
        if (!window_start && !hi) { ml[0] = -__builtin_inff(); ml[1] = 0.0f; }
        return;
    }

    // Every lane fetches its share of the next step while it multiplies V, and puts it in LDS at the end
    const h8* from = ((const h8*) &steps[((size_t) batch * NKV + head / GROUP) * window_steps + start_step]) + threadIdx.x;
    h8 piece[PIECES];
    auto fetch = [&](int n) { UNROLL for (int i = 0; i < PIECES; ++i) piece[i] = from[(n * PIECES + i) * WAVES * 32]; IN_ORDER; };
    auto land = [&](int n) { h8* to = ((h8*) &buffer[n % 2]) + threadIdx.x; UNROLL for (int i = 0; i < PIECES; ++i) to[i * WAVES * 32] = piece[i]; };
    fetch(0); land(0);

#if RDNA_GFX12
    h8 qb[D];
    UNROLL for (int d = 0; d < D; ++d) qb[d] = rows[(size_t) blockIdx.y * (gridDim.x * WAVES) + row0 / 16].q[d][lane];
#else
    h16 qb[D];
    UNROLL for (int d = 0; d < D; ++d) qb[d] = rows[(size_t) blockIdx.y * (gridDim.x * WAVES) + row0 / 16].q[d][l16];
#endif
    IN_ORDER;

    constexpr float V_UNIT = QUANT ? (1.0f / (float) (1 << (VB - 1))) : 1.0f;
    const float prev_m = window_start ? ml[0] : NONE;
    const bool has_prev = window_start && (prev_m > NONE);
    float top = has_prev ? prev_m : NONE;
    float l = (has_prev && !hi) ? ml[1] : 0.0f;
    f8 acc[D], scale = f8{1, 1, 1, 1, 1, 1, 1, 1};
    bool first_entry = true;
    for (int n = 0, ready = -1; ; first_entry = false)
    {
        UNROLL for (int d = 0; d < D; ++d)
        {
            UNROLL for (int v = 0; v < 8; ++v)
            {
#if RDNA_GFX12
                const int r_off = v;
                const float r_top = hi ? readlane(top, 8 + v) : readlane(top, v);
#else
                const int r_off = 2 * v;
                const float r_top = hi ? readlane(top, 2 * v + 1) : readlane(top, 2 * v);
#endif
                const bool row_kept = !first_entry || (window_start && (r_top > NONE));
                acc[d][v] = row_kept ? sums[r_off * HD + d * 16] * scale[v] * (1.0f / V_UNIT) : 0.0f;
            }
            IN_ORDER;
        }
        f8 s;
        for (; n < count; ++n)
        {
            if (n != ready) { __syncthreads(); ready = n; }
            const Step& step = buffer[n % 2]; const bool more = n + 1 < count;
            if (row0 >= q_len) { if (more) { fetch(n + 1); land(n + 1); } continue; }

            s = f8{0, 0, 0, 0, 0, 0, 0, 0};
#if RDNA_GFX12
            UNROLL for (int d = 0; d < D; ++d) s = WMMA(step.k[d][lane], qb[d], s);
#else
            UNROLL for (int d = 0; d < D; ++d) s = WMMA(step.k[d][l16], qb[d], s);
#endif
            if constexpr ((float)(SOFTCAP) > 0.0f)
            {
                constexpr float cap = (float)(SOFTCAP);
                constexpr float inv_cap = cap > 0.0f ? (1.0f / cap) : 0.0f;
                constexpr float cap_log2 = cap * LOG2E;
                UNROLL for (int v = 0; v < 8; ++v) s[v] = fast_tanh(s[v] * inv_cap) * cap_log2;
            }

            const int step_tok0 = window_start + (start_step + n) * 16;
            const int q_row = row0 + l16;
            const bool hi_edge = CAUSAL ? (step_tok0 + 16 > past + row0 + 1) : (step_tok0 + 16 > past + q_len);
            const bool lo_edge = (WINDOW_LEFT >= 0) && (step_tok0 < past + row0 + 15 - WINDOW_LEFT);
            if (q_row >= q_len)
            {
                UNROLL for (int v = 0; v < 8; ++v) s[v] = NONE;
            }
            else if (hi_edge || lo_edge)
            {
                const int hi_lim = CAUSAL ? (past + q_row) : (past + q_len - 1);
                UNROLL for (int v = 0; v < 8; ++v)
                {
#if RDNA_GFX12
                    const int tok = step_tok0 + hi * 8 + v;
#else
                    const int tok = step_tok0 + 2 * v + hi;
#endif
                    bool masked = tok > hi_lim;
                    if constexpr (WINDOW_LEFT >= 0) masked |= (tok < past + q_row - WINDOW_LEFT);
                    if (masked) s[v] = NONE;
                }
            }
            if (__builtin_amdgcn_ballot_w32(q_row < q_len && most(s) > top + 8.0f)) break;

            h8 p; UNROLL for (int v = 0; v < 8; ++v) p[v] = (_Float16) ex2(s[v] - top);
            l += sum(p);
            if (more) fetch(n + 1);
#if RDNA_GFX12
            UNROLL for (int d = 0; d < D; ++d) acc[d] = WMMA(p, step.v[d][lane], acc[d]);
#else
            typedef u32 u32x4 __attribute__((ext_vector_type(4)));
            const u32x4 pm = __builtin_bit_cast(u32x4, p);
            u32x4 po;
            UNROLL for (int i = 0; i < 4; ++i) po[i] = __shfl_xor(pm[i], 16);
            const h8 ev = hi ? __builtin_bit_cast(h8, po) : p;
            const h8 od = hi ? p : __builtin_bit_cast(h8, po);
            h16 p16;
            UNROLL for (int v = 0; v < 8; ++v) { p16[2 * v] = ev[v]; p16[2 * v + 1] = od[v]; }
            UNROLL for (int d = 0; d < D; ++d) acc[d] = WMMA(p16, step.v[d][l16], acc[d]);
#endif
            if (more) land(n + 1);
        }
        UNROLL for (int d = 0; d < D; ++d)
        {
            UNROLL for (int v = 0; v < 8; ++v)
            {
#if RDNA_GFX12
                sums[v * HD + d * 16] = acc[d][v] * V_UNIT;
#else
                sums[(2 * v) * HD + d * 16] = acc[d][v] * V_UNIT;
#endif
            }
            IN_ORDER;
        }
        if (n >= count) break;
        const float x = most(s), m = fmaxf(top, fmaxf(x, __shfl_xor(x, 16))), a = ex2(top - m);
        top = m; l *= a;
#if RDNA_GFX12
        UNROLL for (int v = 0; v < 8; ++v) scale[v] = hi ? readlane(a, 8 + v) : readlane(a, v);
#else
        UNROLL for (int v = 0; v < 8; ++v) scale[v] = hi ? readlane(a, 2 * v + 1) : readlane(a, 2 * v);
#endif
    }
    l += __shfl_xor(l, 16);
    if (!hi) { ml[0] = top == NONE ? -__builtin_inff() : top; ml[1] = l; }
}
