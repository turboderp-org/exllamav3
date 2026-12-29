// Prefill attention over a quantized K/V cache on CUDA tensor cores (mma.sync, m16n8k16), in two kernels. paged_attn_unpack turns a window of the
// cache into fp16 tiles whose bytes are already in the order in which the lanes want their mma operands, once for all the rows of a chunk.
// paged_attn_tiles attends to the window, adding to the partials (o, m, l) of the windows before it; the Triton combine kernel merges its splits.
//
// Every warp owns RW rows of one head: q, the sums and the weights stay in its registers. Shared memory only holds STAGES tiles, each fetched
// with one bulk copy while the ones before it are used, and an mbarrier a tile is all the synchronization there is. Sums are fp32 throughout.
// Further macros: WARPS, TILE (tokens, a multiple of 16) and STAGES.

constexpr int RW = 4096 / HD, RT = RW / 16, ROWS = WARPS * RW;
constexpr int KS = HD / 16, VS = HD / 8;                // mma steps of q @ K^T, and 8-dim fragments of p @ V

// 16 tokens in fp16, as the mma operands of each lane: k [step] tokens 0-7 and 8-15, v [f / 2] fragments f and f + 1
struct Step { uint4 k[KS][32], v[VS / 2][32]; };
struct Tile { Step step[TILE / 16]; };

// A window of the cache, unpacked once for all the rows that will read it: tiles[batch][K/V head][tile]
constexpr int UW = 4;
extern "C" __global__ void __launch_bounds__(UW * 32) paged_attn_unpack
(
    Tile* __restrict__ tiles, const u32* __restrict__ k_cache, const u32* __restrict__ v_cache, const int* __restrict__ block_table,
    const u16* __restrict__ k_scales, const u16* __restrict__ v_scales, int pages_per_seq, int window_start
)
{
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, lq = lane % 4, ln = lane / 4, token = window_start + blockIdx.x * TILE;
    const size_t at = ((size_t) block_table[blockIdx.z * pages_per_seq + token / PAGE] * PAGE + token % PAGE) * W + blockIdx.y * G;
    Tile& tile = tiles[((size_t) blockIdx.z * NKV + blockIdx.y) * gridDim.x + blockIdx.x];
    for (int w = warp; w < TILE / 8 * GQ; w += UW)      // K: 8 tokens (n), a quarter of the groups (g)
    {
        const int n = w / GQ, g = w % GQ, t = n * 8 + ln, group = lq * GQ + g; const u32 scale = k_scales[at + t * W + group] * 0x10001u; const u32* p = k_cache + (at + t * W + group) * KB;
        u32 x[KB]; UNROLL for (int i = 0; i < KB; ++i) x[i] = p[i];
        UNROLL for (int b = 0; b < 4; ++b)
        {
            Planes<KB> y; y.load(x, x + b / 2, x + plane4<KB>(b));
            UNROLL for (int odd = 0; odd < 2; ++odd)
            {
                const u32 z = y.bytes(b, odd);
                ((uint2*) &tile.step[n / 2].k[g * 8 + b * 2 + odd][lane])[n % 2] = make_uint2(values<KB>(__byte_perm(z, 0x64646464u, 0x4140), scale), values<KB>(__byte_perm(z, 0x64646464u, 0x4342), scale));
            }
        }
    }
    for (int w = warp; w < TILE / 16 * (G / 2); w += UW)      // V: 16 tokens (c), two groups (g)
    {
        const int c = w / (G / 2), g = w % (G / 2), group = g * 2 + ln / 4, o = ln % 4; u32 e[4], d[4], scale[2];
        UNROLL for (int i = 0; i < 4; ++i)
        {
            const int t = c * 16 + lq * 2 + i % 2 + i / 2 * 8; const u32* p = v_cache + (at + t * W + group) * VB; Planes<VB> y; y.load(p, p + o / 2, p + plane4<VB>(o)); e[i] = y.bytes(o, 0); d[i] = y.bytes(o, 1);
            scale[i / 2] = i % 2 ? scale[i / 2] | (u32) v_scales[at + t * W + group] << 16 : v_scales[at + t * W + group];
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

struct alignas(128) Shared { Tile tile[STAGES]; unsigned long long landed[STAGES], free[STAGES]; };
extern __shared__ char shared_memory[];

FI u32 offset(const void* p) { return (u32) __cvta_generic_to_shared(p); }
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
    const int first = block * ROWS, past = cache_seqlens[batch], visible = min(past + min(first + ROWS, q_len) - window_start, window_tiles * TILE);
    const int split_len = ((visible + num_splits - 1) / num_splits + TILE - 1) / TILE * TILE, start = split * split_len, count = (min(split_len, visible - start) + TILE - 1) / TILE;
    const size_t slot = (((size_t) block * gridDim.y + blockIdx.y) * num_splits + split) * ROWS;
    if (count <= 0)
    {
        if (!window_start) for (int r = tid; r < ROWS; r += WARPS * 32) { partial_ml[(slot + r) * 2] = __int_as_float(0xff800000); partial_ml[(slot + r) * 2 + 1] = 0.0f; }
        return;
    }

    // The warp's RW rows of q, rotated like the cache (a normalized Hadamard transform of every 32 values), as mma operands: a lane holds rows ln and
    // ln + 8 of every 16. Step (group g, block b, odd) takes values odd, odd + 2, then odd + 4, odd + 6 of group lq * GQ + g
    const int row0 = first + warp * RW;
    uint4 qa[RT][KS];
    UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int v = 0; v < 2; ++v) UNROLL for (int g = 0; g < GQ; ++g)
    {
        const int row = row0 + t * 16 + ln + v * 8; float x[32];
        const u16* p = q + ((size_t) (batch * q_len + row) * (NKV * GROUP) + head) * HD + (lq * GQ + g) * 32;
        UNROLL for (int i = 0; i < 32; ++i) x[i] = row < q_len ? from_half(p[i]) : 0.0f;
        UNROLL for (int h = 1; h < 32; h *= 2) UNROLL for (int i = 0; i < 32; ++i) if (!(i & h)) { const float a = x[i], b = x[i + h]; x[i] = a + b; x[i + h] = a - b; }
        UNROLL for (int b = 0; b < 4; ++b) UNROLL for (int odd = 0; odd < 2; ++odd)
        {
            const float c = 0.17677669529663687f, *y = x + b * 8 + odd; const u32 lo = pack2(y[0] * c, y[2] * c), hi = pack2(y[4] * c, y[6] * c); uint4& a = qa[t][g * 8 + b * 2 + odd];
            if (v) { a.y = lo; a.w = hi; } else { a.x = lo; a.z = hi; }
        }
    }

    // Running maximum and sum of weights of the lane's rows, and the output, columns of the V operand by fragments: zero, or as the last window left them
    float acc[RT][VS][4], top[RT][2], l[RT][2];
    auto partial = [&](int t, int v) { return slot + warp * RW + t * 16 + ln + v * 8; };
    auto dim = [&](int f, int i) { const int n = lq * 2 + i; return (f / 8 * 2 + n / 4) * 32 + n % 4 * 8 + f % 8; };       // n: the lane that holds column n
    UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int v = 0; v < 2; ++v)
    {
        const size_t r = partial(t, v);
        top[t][v] = window_start ? fmaxf(partial_ml[r * 2], NONE) : NONE; l[t][v] = window_start && lq == 0 ? partial_ml[r * 2 + 1] : 0.0f;
        UNROLL for (int f = 0; f < VS; ++f) UNROLL for (int i = 0; i < 2; ++i) acc[t][f][v * 2 + i] = window_start ? partial_o[r * HD + dim(f, i)] / UNIT<VB> : 0.0f;
    }
    const float to_log2 = (float) (SCALE) * 1.4426950408889634f * UNIT<KB>;
    if (tid < STAGES) { init(&sm.landed[tid], 1); init(&sm.free[tid], WARPS); }
    __syncthreads();
    const Tile* from = tiles + ((size_t) batch * NKV + kv_head) * window_tiles + start / TILE;
    auto fetch = [&](int n) { if (n < count) { expect(&sm.landed[n % STAGES], sizeof(Tile)); bulk(&sm.tile[n % STAGES], from + n, sizeof(Tile), &sm.landed[n % STAGES]); } };
    if (tid == 0) UNROLL for (int n = 0; n < STAGES; ++n) fetch(n);
    for (int n = 0; n < count; ++n)
    {
        wait(&sm.landed[n % STAGES], n / STAGES);
        UNROLL for (int c = 0; c < TILE / 16; ++c)
        {
            // The buffer of the last tile is refilled halfway through this one, when everybody is likely to be done with it
            if (c == TILE / 32 && tid == 0 && n) { wait(&sm.free[(n - 1) % STAGES], (n - 1) / STAGES); fetch(n - 1 + STAGES); }
            const Step& step = sm.tile[n % STAGES].step[c]; const int token = window_start + start + n * TILE + c * 16;

            float s[RT][2][4];                          // rows 16 t + ln + 8 (i / 2), tokens 8 h + 2 lq + i % 2
            UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int i = 0; i < 4; ++i) s[t][h][i] = 0;
            UNROLL for (int k = 0; k < KS; ++k)
            {
                const uint4 x = step.k[k][lane]; const u32 b[4] = { x.x, x.y, x.z, x.w };
                UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int h = 0; h < 2; ++h) mma(s[t][h], qa[t][k], b + h * 2);
            }

            // Weights are held against the rows' running maxima, which move only when a score is more than 2^8 above: rare after the first tokens
            bool over = false;
            const bool edge = token + 16 > past + row0 + 1;
            UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int i = 0; i < 4; ++i)
            {
                s[t][h][i] *= to_log2;
                if (edge && token + h * 8 + lq * 2 + i % 2 > past + row0 + t * 16 + ln + i / 2 * 8) s[t][h][i] = NONE;
                over |= s[t][h][i] - top[t][i / 2] > 8.0f;
            }
            if (__any_sync(~0u, over))
                UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int v = 0; v < 2; ++v)
                {
                    float x = fmaxf(top[t][v], fmaxf(fmaxf(s[t][0][v * 2], s[t][0][v * 2 + 1]), fmaxf(s[t][1][v * 2], s[t][1][v * 2 + 1])));
                    x = fmaxf(x, __shfl_xor_sync(~0u, x, 1)); x = fmaxf(x, __shfl_xor_sync(~0u, x, 2));
                    const float a = ex2(top[t][v] - x); top[t][v] = x; l[t][v] *= a;
                    UNROLL for (int f = 0; f < VS; ++f) { acc[t][f][v * 2] *= a; acc[t][f][v * 2 + 1] *= a; }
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
            UNROLL for (int f = 0; f < VS; f += 2)
            {
                const uint4 x = step.v[f / 2][lane]; const u32 b[4] = { x.x, x.y, x.z, x.w };
                UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int i = 0; i < 2; ++i) mma(acc[t][f + i], p[t], b + i * 2);
            }
        }
        __threadfence_block();          // or the signal overtakes the warp's last reads of the tile, and the refill them
        if (lane == 0) arrive(&sm.free[n % STAGES]);
    }

    UNROLL for (int t = 0; t < RT; ++t) UNROLL for (int v = 0; v < 2; ++v)
    {
        const size_t r = partial(t, v);
        float x = l[t][v]; x += __shfl_xor_sync(~0u, x, 1); x += __shfl_xor_sync(~0u, x, 2);
        if (lq == 0) { partial_ml[r * 2] = top[t][v] == NONE ? __int_as_float(0xff800000) : top[t][v]; partial_ml[r * 2 + 1] = x; }
        UNROLL for (int f = 0; f < VS; ++f) UNROLL for (int i = 0; i < 2; ++i) partial_o[r * HD + dim(f, i)] = acc[t][f][v * 2 + i] * UNIT<VB>;
    }
}
