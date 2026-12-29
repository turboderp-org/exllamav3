// Prefill attention over a quantized K/V cache for AMD RDNA4 (gfx12, wave32), in three kernels compiled per shape by hipRTC from
// modules/attention_fn/rdna4_prefill.py. paged_attn_unpack turns a window of the cache into fp16 steps of 16 tokens whose bytes are already in the order
// in which the lanes want their v_wmma operands, once for all the rows of a chunk; paged_attn_rotate does the same to q. paged_attn_tiles attends to
// the window, adding to the partials (o, m, l) of the windows before it, and the Triton combine kernel merges its splits.
//
// Every wave owns 16 rows of one head and keeps their q, sums and weights in its registers. The 8 waves of a work group share the steps they read
// through LDS, with one barrier a step. Scores are computed as K @ q^T, which leaves them in the lanes that need them as the left operand of p @ V.
// Shape macros: HD (head_dim, 128 or 256), NKV and GROUP (K/V heads, query heads per K/V head), KB and VB (cache bits), SCALE.
//
// gfx12 v_wmma_f32_16x16x16_f16, lane L: A = row L % 16, B = column L % 16, both k = 8 * (L / 16) .. + 7; C[v] = row 8 * (L / 16) + v, column L % 16.
typedef unsigned int u32;
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
#define FI __device__ __forceinline__
#define UNROLL _Pragma("unroll")
#define IN_ORDER asm volatile("" ::: "memory")           // keeps the compiler from loading ahead into registers it does not have
#define WMMA __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12

constexpr int PAGE = 256, G = HD / 32, W = NKV * G;     // tokens; 32-value groups per head and per token
constexpr int WAVES = 8, ROWS = WAVES * 16, D = HD / 16;        // rows of a program; 16-dim steps of a head
constexpr float NONE = -1e30f;                          // a hidden token's score, and the running maximum of a row that has seen no token
struct Step { h8 k[D][32], v[D][32]; };                 // 16 tokens: K as A operand (token by dim), V as B operand (token by dim)
struct Rows { h8 q[D][32]; };                           // 16 rows of a head as B operand
constexpr int PIECES = 2 * D / WAVES;                   // operands of a step that each lane fetches

// Value j of a 32-value group of B words: the bit planes of B (8, 4, 2, 1), widest first, value j at bit j * width
template <int B> FI int raw(const u32* w, int j)
{
    int r = 0;
    UNROLL for (int b = 8; b; b >>= 1) if (B & b) { r = r << b | (w[j * b / 32] >> (j * b % 32) & ((1 << b) - 1)); w += b; }
    return r;
}
// x -> x @ H32, normalized: the rotation the cache is stored in
FI void rotate(float (&x)[32])
{
    UNROLL for (int h = 1; h < 32; h *= 2) UNROLL for (int i = 0; i < 32; ++i) if (!(i & h)) { const float a = x[i], b = x[i + h]; x[i] = a + b; x[i + h] = a - b; }
    UNROLL for (int i = 0; i < 32; ++i) x[i] *= 0.17677669529663687f;
}

FI float ex2(float x) { return __builtin_amdgcn_exp2f(x); }         // exp2f without its care for results that are denormals
FI float readlane(float x, int lane) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), lane)); }
FI float most(f8 x) { return fmaxf(fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])), fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7]))); }
FI float sum(h8 x)
{
    typedef _Float16 h2 __attribute__((ext_vector_type(2))); const h2 one = {1, 1}; float r = 0;
    UNROLL for (int i = 0; i < 8; i += 2) r = __builtin_amdgcn_fdot2(h2{x[i], x[i + 1]}, one, r, false);
    return r;
}

// steps[batch][K/V head][step]; a thread unpacks one group of one token
extern "C" __global__ __launch_bounds__(16 * G) void paged_attn_unpack
(
    Step* __restrict__ steps, const u32* __restrict__ k_cache, const u32* __restrict__ v_cache, const int* __restrict__ block_table,
    const _Float16* __restrict__ k_scales, const _Float16* __restrict__ v_scales, int pages_per_seq, int window_start
)
{
    const int t = threadIdx.x / G, g = threadIdx.x % G, token = window_start + blockIdx.x * 16 + t;
    const size_t at = ((size_t) block_table[blockIdx.z * pages_per_seq + token / PAGE] * PAGE + token % PAGE) * W + blockIdx.y * G + g;
    Step& step = steps[((size_t) blockIdx.z * NKV + blockIdx.y) * gridDim.x + blockIdx.x];
    u32 k[KB], v[VB]; const float ks = k_scales[at], vs = v_scales[at];
    UNROLL for (int i = 0; i < KB; ++i) k[i] = k_cache[at * KB + i];
    UNROLL for (int i = 0; i < VB; ++i) v[i] = v_cache[at * VB + i];
    UNROLL for (int b = 0; b < 4; ++b)
    {
        h8 x; UNROLL for (int i = 0; i < 8; ++i) x[i] = (_Float16) ((raw<KB>(k, b * 8 + i) - (1 << (KB - 1)) + 0.5f) * ks);
        step.k[g * 2 + b / 2][b % 2 * 16 + t] = x;
    }
    UNROLL for (int i = 0; i < 32; ++i) ((_Float16*) &step.v[g * 2 + i / 16][t / 8 * 16 + i % 16])[t % 8] = (_Float16) ((raw<VB>(v, i) - (1 << (VB - 1)) + 0.5f) * vs);
}

// rows[batch * head][16 rows]: q rotated like the cache, times what makes the scores base 2 logits. A thread takes one group of one row
extern "C" __global__ __launch_bounds__(16 * G) void paged_attn_rotate(Rows* __restrict__ rows, const _Float16* __restrict__ q, int q_len)
{
    const int r = threadIdx.x / G, g = threadIdx.x % G, row = blockIdx.x * 16 + r; float x[32];
    const _Float16* p = q + ((size_t) (blockIdx.y / (NKV * GROUP) * q_len + row) * (NKV * GROUP) + blockIdx.y % (NKV * GROUP)) * HD + g * 32;
    UNROLL for (int i = 0; i < 32; ++i) x[i] = row < q_len ? (float) p[i] : 0.0f;
    rotate(x);
    Rows& to = rows[(size_t) blockIdx.y * gridDim.x + blockIdx.x];
    UNROLL for (int b = 0; b < 4; ++b)
    {
        h8 y; UNROLL for (int i = 0; i < 8; ++i) y[i] = (_Float16) (x[b * 8 + i] * (float) (SCALE) * 1.4426950408889634f / (1 << (KB - 1)));
        to.q[g * 2 + b / 2][b % 2 * 16 + r] = y;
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
    const int row0 = block * ROWS + wave * 16, past = cache_seqlens[batch], visible = min(past + min((block + 1) * ROWS, q_len) - window_start, window_steps * 16);
    const int split_len = ((visible + num_splits - 1) / num_splits + 15) / 16, start = split * split_len, count = min(split_len, (visible + 15) / 16 - start);
    const size_t slot = (((size_t) block * gridDim.y + blockIdx.y) * num_splits + split) * ROWS + wave * 16;
    float* const ml = partial_ml + (slot + l16) * 2; float* const sums = partial_o + (slot + hi * 8) * HD + l16;
    if (count <= 0)
    {
        if (!window_start && !hi) { ml[0] = -__builtin_inff(); ml[1] = 0.0f; }
        return;
    }

    // Every lane fetches its share of the next step while it multiplies V, when the scores have left their registers, and puts it in LDS at the end
    const h8* from = steps[((size_t) batch * NKV + head / GROUP) * window_steps + start].k[0] + threadIdx.x;
    h8 piece[PIECES];
    auto fetch = [&](int n) { UNROLL for (int i = 0; i < PIECES; ++i) piece[i] = from[(n * PIECES + i) * WAVES * 32]; IN_ORDER; };
    auto land = [&](int n) { h8* to = buffer[n % 2].k[0] + threadIdx.x; UNROLL for (int i = 0; i < PIECES; ++i) to[i * WAVES * 32] = piece[i]; };
    fetch(0); land(0);

    h8 qb[D];                                           // row l16 of the wave, dims 16 d + 8 hi ..
    UNROLL for (int d = 0; d < D; ++d) qb[d] = rows[(size_t) blockIdx.y * (gridDim.x * WAVES) + row0 / 16].q[d][lane];
    IN_ORDER;

    // Running maximum and sum of weights of row l16, and the output, rows 8 hi + v by dims 16 d + l16. Weights are held against the maximum. When a
    // score is more than 2^8 above it (rare after the first tokens) the loop ends early, the sums go to the partials and come back scaled, as they do
    // between windows, and the loop takes up the step again: scaling them in place would need more registers than there are
    constexpr float V_UNIT = 1.0f / (1 << (VB - 1));
    float top = window_start ? fmaxf(ml[0], NONE) : NONE, l = window_start && !hi ? ml[1] : 0.0f;
    f8 acc[D], scale = f8{1, 1, 1, 1, 1, 1, 1, 1}; bool kept = window_start;
    for (int n = 0, ready = -1; ; kept = true)
    {
        UNROLL for (int d = 0; d < D; ++d)
        {
            UNROLL for (int v = 0; v < 8; ++v) acc[d][v] = kept ? sums[v * HD + d * 16] * scale[v] * (1.0f / V_UNIT) : 0.0f;
            IN_ORDER;
        }
        f8 s;
        for (; n < count; ++n)
        {
            if (n != ready) { __syncthreads(); ready = n; }     // the step is complete, and nobody reads the last one any more
            const Step& step = buffer[n % 2]; const bool more = n + 1 < count;
            if (row0 >= q_len) { if (more) { fetch(n + 1); land(n + 1); } continue; }

            s = f8{0, 0, 0, 0, 0, 0, 0, 0};             // tokens 8 hi + v, row l16
            UNROLL for (int d = 0; d < D; ++d) s = WMMA(step.k[d][lane], qb[d], s);
            const int hidden = past + row0 + l16 + 1 - (window_start + (start + n) * 16 + hi * 8);      // the first v that is
            if (window_start + (start + n + 1) * 16 > past + row0 + 1) UNROLL for (int v = 0; v < 8; ++v) if (v >= hidden) s[v] = NONE;
            if (__builtin_amdgcn_ballot_w32(most(s) > top + 8.0f)) break;

            h8 p; UNROLL for (int v = 0; v < 8; ++v) p[v] = (_Float16) ex2(s[v] - top);
            l += sum(p);
            if (more) fetch(n + 1);
            UNROLL for (int d = 0; d < D; ++d) acc[d] = WMMA(p, step.v[d][lane], acc[d]);
            if (more) land(n + 1);
        }
        UNROLL for (int d = 0; d < D; ++d) { UNROLL for (int v = 0; v < 8; ++v) sums[v * HD + d * 16] = acc[d][v] * V_UNIT; IN_ORDER; }
        if (n >= count) break;
        const float x = most(s), m = fmaxf(top, fmaxf(x, __shfl_xor(x, 16))), a = ex2(top - m);
        top = m; l *= a;
        UNROLL for (int v = 0; v < 8; ++v) scale[v] = hi ? readlane(a, 8 + v) : readlane(a, v);
    }
    l += __shfl_xor(l, 16);
    if (!hi) { ml[0] = top == NONE ? -__builtin_inff() : top; ml[1] = l; }
}
