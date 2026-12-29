// Shared by the CUDA paged attention kernels (paged_attn_quant.cuh, paged_attn_tiles.cuh), which modules/attention_fn/cuda_paged.py compiles per
// shape with NVRTC. Shape macros: HD (head_dim, 128 or 256), NKV and GROUP (K/V heads, query heads per K/V head), KB and VB (cache bits), SCALE.

typedef unsigned int u32;
typedef unsigned short u16;
#define FI __device__ __forceinline__
#define UNROLL _Pragma("unroll")

constexpr int PAGE = 256;                               // tokens
constexpr int G = HD / 32, W = NKV * G, GQ = HD / 128;  // 32-value groups per head, per token, and per quarter of the lanes
constexpr float NONE = -1e30f;                          // a hidden token's score, and the running maximum of a row that has seen no token
static_assert(HD == 128 || HD == 256, "shape");

FI u32 sub2(u32 a, u32 b) { u32 r; asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
FI u32 mul2(u32 a, u32 b) { u32 r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
FI u32 fma2(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
FI u32 pack2(float lo, float hi) { u32 r; asm("{ .reg .b16 a, b; cvt.rn.f16.f32 a, %1; cvt.rn.f16.f32 b, %2; mov.b32 %0, {a, b}; }" : "=r"(r) : "f"(lo), "f"(hi)); return r; }
FI float sum2(u32 x) { float r; asm("{ .reg .b16 a, b; .reg .f32 c, d; mov.b32 {a, b}, %1; cvt.f32.f16 c, a; cvt.f32.f16 d, b; add.f32 %0, c, d; }" : "=f"(r) : "r"(x)); return r; }
FI float from_half(u32 x) { float r; asm("{ .reg .b16 h; cvt.u16.u32 h, %1; cvt.f32.f16 %0, h; }" : "=f"(r) : "r"(x)); return r; }
FI float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
// c += a @ b, 16 x 8 x 16. Lane l holds rows l / 4 and l / 4 + 8, columns 2 (l % 4) and + 1 of c; the same rows, k 2 (l % 4), + 1, + 8, + 9 of a;
// those k of column l / 4 of b
FI void mma(float* c, const uint4& a, const u32* b)
{
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b[0]), "r"(b[1]));
}

// The bit planes a lane needs for block o (8 values) of a group: a group of B bits is B words, its planes 8, 4, 2 or 1 bits wide, widest first
template <int B> struct Planes
{
    u32 w[(B & 1) + (B >> 1 & 1) + (B >> 2 & 1) + (B == 8) * 2];
    // p: the group's first word; p2 and p4: plus the block's offset in a 2-bit and in a 4 or 8-bit plane
    FI void load(const u32* p, const u32* p2, const u32* p4)
    {
        int n = 0;
        if constexpr (B == 8) { const uint2 x = *(const uint2*) p4; w[0] = x.x; w[1] = x.y; }
        if constexpr (B & 4) w[n++] = p4[0];
        if constexpr (B & 2) w[n++] = p2[B & 4];
        if constexpr (B & 1) w[n] = p[B & 6];
    }
    // Values odd, odd + 2, odd + 4, odd + 6 of the block, one per byte: 2 raw + 1, or raw at 8 bits, where that has no room
    FI u32 bytes(int o, int odd) const
    {
        if constexpr (B == 8) return odd ? __byte_perm(w[0], w[1], 0x7531) : __byte_perm(w[0], w[1], 0x6420);
        u32 r = 0; int n = 0;
        if constexpr (B & 4) r = (w[n++] >> (odd * 4)) & 0x0f0f0f0fu;
        if constexpr (B & 2) { u32 x = (w[n++] >> (o % 2 * 16 + odd * 2)) & 0x3333u; x = (x | x << 8) & 0x00ff00ffu; x = (x | x << 4) & 0x03030303u; r = r << 2 | x; }
        if constexpr (B & 1) r = r << 1 | (((w[n] >> (o * 8 + odd) & 0x55u) * 0x41041u) & 0x01010101u);
        return r * 2 + 0x01010101u;
    }
};
template <int B> FI int plane4(int o) { return B == 8 ? o * 2 : o; }
// Two of those bytes, each under a 0x64 (0x6400 is 1024.0, with a unit last place), to (raw - 2^(B - 1) + 0.5) * scale, in units of 1 / UNIT<B>
template <int B> FI u32 values(u32 x, u32 scale)
{
    if constexpr (B < 8) return mul2(sub2(x, (0x6400u + (1u << B)) * 0x10001u), scale);
    return fma2(sub2(x, 0x64806480u), scale, mul2(scale, 0x38003800u));
}
template <int B> constexpr float UNIT = 1.0f / (1 << (B < 8 ? B : 7));
