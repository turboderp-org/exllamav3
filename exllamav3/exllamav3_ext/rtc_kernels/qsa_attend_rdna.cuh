// Union-grouped sparse attention of a prompt (QSA) over an FP16 cache on the matrix cores of RDNA3 (gfx11), compiled via hipRTC.
// A drop-in for _qsa_union_attn_kernel (modules/attention_fn/qsa_triton.py) where four tokens share a list of blocks.
//
// A workgroup computes the 8 heads of four tokens that share a head of keys and values, 16 keys at a time: scores, an online
// softmax, and the sums of the values, each behind the loads of the next keys.
//
// Macros: NKV (heads of keys and values), SCALE
//
// Ported from Gufo (license below), src/families/qwen/qwen4exp_engine/rocm/kernels_attention.hip.cpp: WmmaCausalAttentionKernel
// in its layout for sparse windows. Unlike there, keys come from the union lists and the cache is paged and FP16.
//
// MIT License
//
// Copyright (c) 2026 gufo contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

typedef unsigned char u8;
typedef unsigned int u32;
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
typedef int i4 __attribute__((ext_vector_type(4)));
typedef u32 u4 __attribute__((ext_vector_type(4)));
#define FI __device__ __forceinline__
#define UNROLL _Pragma("unroll")

constexpr int THREADS = 256, WARPS = THREADS / 32;
constexpr int HD = 256;                         // of a head
constexpr int GQA = 8;                          // heads to a key head
constexpr int QUERIES = 4;                      // tokens that share a list
constexpr int RATIO = 4;                        // keys of a block
constexpr int KEYS = 16;                        // keys of a tile
constexpr int TILE_BLOCKS = KEYS / RATIO;
constexpr int ROWS = QUERIES * GQA;             // a row is a head of a token
constexpr int ROW_BLOCKS = ROWS / 16;
constexpr int K_STRIDE = HD + 8;                // keeps the lanes of a fragment read on different LDS banks
constexpr float NOTHING = -1.0e30f;             // maximum of a row before its first key

// Values are in LDS by dimension, a row of 16 keys to each: eight halves of padding after every fourth row put any eight
// neighboring rows on 32 different banks
__device__ constexpr int v_row(int dim) { return dim * KEYS + dim / 4 * 8; }

struct Tile
{
    i4 start;                       // first token of each block in the cache
    u32 wanted;                     // a byte to a block, with a bit for each token that attends to it. 0 past the end of the list
    int first;                      // index of the first block
};

FI float exp_fast(float v) { return __builtin_amdgcn_exp2f(v * 1.44269504f); }
FI int pick(i4 a, int i) { return i == 0 ? a.x : i == 1 ? a.y : i == 2 ? a.z : a.w; }
FI h16 fragment(u4 a, u4 b)
{
    const u4 v[2] = { a, b };
    return __builtin_bit_cast(h16, v);
}
FI h16 lds_fragment(const _Float16* p) { return fragment(((const u4*) p)[0], ((const u4*) p)[1]); }
FI f8 wmma(h16 x, h16 y, f8 sum) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, y, sum); }
FI u32 narrow(float x, float y) { return __builtin_bit_cast(u32, (h2) { (_Float16) x, (_Float16) y }); }

template <int CTRL>
FI float swap(float v) { return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), CTRL, 0xF, 0xF, false)); }

// Orders LDS alone: __syncthreads would also drain the loads in flight for the next step
FI __attribute__((convergent)) void lds_barrier()
{
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

extern "C" __global__ __launch_bounds__(THREADS) void qsa_union_attn
(
    const _Float16* q_rows,         // (R, NKV * GQA, HD)
    const _Float16* k_cache,        // (tokens of the cache, NKV, HD)
    const _Float16* v_cache,
    const int* union_phys,          // (groups, max_u)
    const u8* union_masks,          // (groups, max_u)
    const int* union_len,           // (groups)
    _Float16* out,                  // (R, NKV * GQA, HD)
    const int R,
    const int pos0,
    const int max_u
)
{
    __shared__ __attribute__((aligned(16))) _Float16 k_lds[KEYS * K_STRIDE];
    __shared__ __attribute__((aligned(16))) _Float16 v_lds[v_row(HD)];
    __shared__ __attribute__((aligned(16))) float s_lds[2][ROW_BLOCKS][16][KEYS + 1];
    __shared__ __attribute__((aligned(16))) _Float16 p_lds[ROWS][KEYS + 8];
    __shared__ float row_sum[ROWS];
    __shared__ float row_scale[ROWS];
    __shared__ int rescaled_at[ROW_BLOCKS];     // last tile in which a row got a new maximum

    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, sub = lane % 16;
    const int upper = lane / 16;
    // Groups that read the same keys are neighbors in the launch order, for the caches' sake
    const int kv_head = blockIdx.x % NKV, group = blockIdx.x / NKV;
    const int first = group * QUERIES, pos = pos0 + first;
    // The list ends with the blocks from the first token's own one on, in which keys can be ahead of a query
    const int own_block = (pos + 1) / RATIO;
    const int last = pos + min(QUERIES, R - first) - 1;
    const int count = __builtin_amdgcn_readfirstlane(union_len[group]);
    const int tiles = (count + TILE_BLOCKS - 1) / TILE_BLOCKS;
    const int tail = count - (last / RATIO - own_block + 1);
    const u4* const starts = (const u4*) (union_phys + (size_t) group * max_u);
    const u32* const masks = (const u32*) (union_masks + (size_t) group * max_u);

    // Scores: two warps to a row block, each with half of the dimensions
    const int s_block = warp % ROW_BLOCKS, s_half = warp / ROW_BLOCKS;
    h16 q[HD / 32];
    if (warp < 2 * ROW_BLOCKS)
    {
        const int row = s_block * 16 + sub, token = first + row / GQA;
        const bool live = token < R;
        const size_t head = (size_t) (live ? token : 0) * (NKV * GQA) + kv_head * GQA + row % GQA;
        const u4* p = (const u4*) (q_rows + head * HD + s_half * (HD / 2));
        u4 v[HD / 16];
        UNROLL
        for (int i = 0; i < HD / 16; ++i) v[i] = p[i];
        UNROLL
        for (int i = 0; i < HD / 32; ++i) q[i] = fragment(v[2 * i], v[2 * i + 1]) * (_Float16) (live ? SCALE : 0.0f);
    }

    f8 o[ROW_BLOCKS][2] = {};                   // the sums of dimensions 16 * warp and 16 * (warp + 8) on, a lane each
    float running_max = NOTHING, running_sum = 0.0f;    // of the row whose softmax the lane works on

    struct Ahead { u4 start; u32 wanted; };     // a tile on its way from memory
    const auto read = [&] (int tile) { return tile < tiles ? Ahead { starts[tile], masks[tile] } : Ahead {}; };
    const auto settle = [&] (const Ahead& a, int tile)
    {
        const auto same = [] (u32 v) { return __builtin_amdgcn_readfirstlane((int) v); };
        return Tile { { same(a.start.x), same(a.start.y), same(a.start.z), same(a.start.w) }, (u32) same(a.wanted), tile * TILE_BLOCKS };
    };
    // Row blocks with a token that attends to any of the tile's keys
    const auto active = [&] (const Tile& t, int rb) { return (t.wanted & (0x03030303u << 2 * rb)) != 0; };
    // First value of a key of the tile, or -1 past the end of the list
    const auto place = [&] (const Tile& t, int key) -> long long
    {
        const int block = key / RATIO;
        return (t.wanted >> 8 * block) & 0xffu ? ((long long) (pick(t.start, block) + key % RATIO) * NKV + kv_head) * HD : -1;
    };

    u4 k_regs[2] = {}, v_regs[2] = {};
    // A warp reads a key at a time, 512 bytes in a row
    const auto load_k = [&] (const Tile& t)
    {
        UNROLL
        for (int i = 0; i < 2; ++i)
        {
            const long long at = place(t, warp + i * WARPS);
            k_regs[i] = at >= 0 ? *(const u4*) (k_cache + at + lane * 8) : u4{};
        }
    };
    const auto stage_k = [&]
    {
        UNROLL
        for (int i = 0; i < 2; ++i) *(u4*) &k_lds[(warp + i * WARPS) * K_STRIDE + lane * 8] = k_regs[i];
    };
    // A lane reads 16 dimensions of one key: the transposed rows are then written without bank conflicts
    const auto load_v = [&] (const Tile& t)
    {
        // Values past the last token's own count as zeros. No token attends to them, but the matrix instruction lines up its
        // products by their exponents: even with a weight of zero, what the cache held there before would change the rounding
        const int index = t.first + sub / RATIO;
        const bool ahead = index >= tail && (own_block + index - tail) * RATIO + sub % RATIO > last;
        const long long at = ahead ? -1 : place(t, sub);
        const u4* p = (const u4*) (v_cache + (at >= 0 ? at : 0) + tid / 16 * 16);
        UNROLL
        for (int i = 0; i < 2; ++i) v_regs[i] = at >= 0 ? p[i] : u4{};
    };
    const auto stage_v = [&]
    {
        // Neighboring lanes hold neighboring keys. They swap halves, so that each stores two keys of a dimension as a word:
        // the even lane those of the even dimensions, the odd lane those of the odd ones
        const bool odd = sub % 2;
        _Float16* const to = v_lds + v_row(tid / 16 * 16) + (odd ? KEYS : 0) + (sub & ~1);
        UNROLL
        for (int i = 0; i < 2; ++i)
        {
            const u32 words[4] = { v_regs[i].x, v_regs[i].y, v_regs[i].z, v_regs[i].w };
            UNROLL
            for (int j = 0; j < 4; ++j)
            {
                const u32 own = words[j];
                const u32 mate = (u32) __builtin_amdgcn_mov_dpp((int) own, 0xB1, 0xF, 0xF, false);
                *(u32*) (to + v_row(i * 8 + 2 * j)) = odd ? __builtin_amdgcn_perm(mate, own, 0x03020706u)
                                                               : __builtin_amdgcn_perm(mate, own, 0x05040100u);
            }
        }
    };

    const auto scores = [&] (const Tile& t)
    {
        if (warp >= 2 * ROW_BLOCKS || !active(t, s_block)) return;
        f8 s = {};
        UNROLL
        for (int i = 0; i < HD / 32; ++i)
        {
            s = wmma(q[i], lds_fragment(&k_lds[sub * K_STRIDE + s_half * (HD / 2) + i * 16]), s);
            if (i % 2) __builtin_amdgcn_sched_barrier(0);       // all fragments at once would cost registers
        }
        UNROLL
        for (int i = 0; i < 8; ++i) s_lds[s_half][s_block][2 * i + upper][sub] = s[i];
    };

    // Four lanes to a row, each with the keys of one block
    const auto softmax = [&] (const Tile& t, int tile)
    {
        const int row = tid / TILE_BLOCKS, seg = tid % TILE_BLOCKS;
        if (row >= ROWS || !active(t, warp / 2)) return;
        const int query = row / GQA;
        const bool wanted = (t.wanted >> (8 * seg + query)) & 1u;
        const int index = t.first + seg;
        // Keys up to the token's own
        const int seen = index >= tail ? pos + query + 1 - (own_block + index - tail) * RATIO : RATIO;
        float s[RATIO];
        UNROLL
        for (int i = 0; i < RATIO; ++i) s[i] = 2.0f * NOTHING;
        if (wanted)
        {
            const float* s0 = &s_lds[0][row / 16][row % 16][seg * RATIO];
            const float* s1 = &s_lds[1][row / 16][row % 16][seg * RATIO];
            float a0[RATIO], a1[RATIO];
            UNROLL
            for (int i = 0; i < RATIO; ++i)
            {
                a0[i] = s0[i];
                a1[i] = s1[i];
            }
            UNROLL
            for (int i = 0; i < RATIO; ++i)
                if (i < seen) s[i] = a0[i] + a1[i];
        }
        float top = __builtin_fmaxf(__builtin_fmaxf(s[0], s[1]), __builtin_fmaxf(s[2], s[3]));
        top = __builtin_fmaxf(top, swap<0xB1>(top));
        top = __builtin_fmaxf(top, swap<0x4E>(top));
        const float before = running_max;
        running_max = __builtin_fmaxf(before, top);
        const float fade = exp_fast(before - running_max);
        float w[RATIO], sum = 0.0f;
        UNROLL
        for (int i = 0; i < RATIO; ++i)
        {
            w[i] = exp_fast(s[i] - running_max);
            sum += w[i];
        }
        *(uint2*) &p_lds[row][seg * RATIO] = make_uint2(narrow(w[0], w[1]), narrow(w[2], w[3]));
        sum += swap<0xB1>(sum);
        sum += swap<0x4E>(sum);
        running_sum = __builtin_fmaf(fade, running_sum, sum);
        if (seg == 0)
        {
            row_scale[row] = fade;
            if (fade != 1.0f) rescaled_at[row / 16] = tile;
        }
    };

    const auto accumulate = [&] (const Tile& t, int tile)
    {
        UNROLL
        for (int rb = 0; rb < ROW_BLOCKS; ++rb)
        {
            if (__builtin_amdgcn_readfirstlane(rescaled_at[rb]) != tile) continue;
            float f[8];
            UNROLL
            for (int i = 0; i < 8; ++i) f[i] = row_scale[rb * 16 + 2 * i + upper];
            UNROLL
            for (int i = 0; i < 8; ++i)
            {
                o[rb][0][i] *= f[i];
                o[rb][1][i] *= f[i];
            }
        }
        h16 v[2];
        UNROLL
        for (int i = 0; i < 2; ++i) v[i] = lds_fragment(&v_lds[v_row((warp + i * WARPS) * 16 + sub)]);
        UNROLL
        for (int rb = 0; rb < ROW_BLOCKS; ++rb)
        {
            if (active(t, rb))
            {
                const h16 p = lds_fragment(p_lds[rb * 16 + sub]);
                UNROLL
                for (int i = 0; i < 2; ++i) o[rb][i] = wmma(p, v[i], o[rb][i]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    // The sweep is pipelined: while a tile's values are added up, the next one is scored; while that one goes through the
    // softmax, its values and the keys after it are staged and the ones behind them load
    if (tid < ROW_BLOCKS) rescaled_at[tid] = -1;
    const Ahead a0 = read(0), a1 = read(1), a2 = read(2);
    Ahead ahead = read(3);
    Tile cur = settle(a0, 0), next = settle(a1, 1), after = settle(a2, 2);
    if (tiles > 0)
    {
        load_k(cur);
        load_v(cur);
    }
    stage_k();
    stage_v();
    if (tiles > 1)
    {
        load_k(next);
        load_v(next);
    }
    lds_barrier();
    if (tiles > 0) scores(cur);
    lds_barrier();
    if (tiles > 0) softmax(cur, 0);
    stage_k();
    if (tiles > 2) load_k(after);
    lds_barrier();
    #pragma nounroll
    for (int tile = 0; tile < tiles; ++tile)
    {
        // LDS holds the keys of the next tile and the values and probabilities of this one
        if (tile + 1 < tiles) scores(next);
        accumulate(cur, tile);
        UNROLL
        for (int rb = 0; rb < ROW_BLOCKS; ++rb)
            UNROLL
            for (int i = 0; i < 2; ++i) asm volatile("" : "+v"(o[rb][i]));      // before the barrier, not behind the softmax
        lds_barrier();
        if (tile + 1 < tiles) softmax(next, tile + 1);
        stage_v();
        stage_k();
        cur = next;
        next = after;
        after = settle(ahead, tile + 3);
        ahead = read(tile + 4);
        if (tile + 3 < tiles) load_k(after);
        if (tile + 2 < tiles) load_v(next);
        lds_barrier();
    }
    if (tid < TILE_BLOCKS * ROWS && tid % TILE_BLOCKS == 0) row_sum[tid / TILE_BLOCKS] = running_sum;
    lds_barrier();

    UNROLL
    for (int rb = 0; rb < ROW_BLOCKS; ++rb)
        UNROLL
        for (int i = 0; i < 2; ++i)
            UNROLL
            for (int j = 0; j < 8; ++j)
            {
                const int row = rb * 16 + 2 * j + upper, token = first + row / GQA;
                if (token >= R) continue;
                const float sum = row_sum[row];
                const size_t at = ((size_t) token * (NKV * GQA) + kv_head * GQA + row % GQA) * HD + (warp + i * WARPS) * 16 + sub;
                out[at] = (_Float16) (sum > 0.0f ? o[rb][i][j] / sum : 0.0f);
            }
}
