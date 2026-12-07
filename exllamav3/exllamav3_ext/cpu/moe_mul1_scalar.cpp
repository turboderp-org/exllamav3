#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_common.h"

namespace exl3_moe_cpu {

namespace {

// -------------------------------------------------------------------------------------------
//   Scalar fallback
// -------------------------------------------------------------------------------------------

template <int bits, bool hb>
void scalar_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1)
{
    const int tiles_k = mat.k / 16;
    const int tiles_n = mat.n / 16;
    constexpr int packed_size = tile_u16(bits, hb);
    constexpr auto perm = make_tc_perm();

    for (int tile_n = tn0; tile_n < tn1; ++tile_n)
    {
        float acc[MAX_M][16] = {};
        for (int tile_k = 0; tile_k < tiles_k; ++tile_k)
        {
            const uint16_t* packed = mat.trellis + (static_cast<size_t>(tile_k) * tiles_n + tile_n) * packed_size;
            float tile[256];

            for (int t = 0; t < 256; ++t)
                tile[perm[t]] = decode_mul1_scalar(decode_state_scalar<bits, hb>(packed, t));

            for (int i = 0; i < m; ++i)
            {
                const float* x = in.tin + static_cast<size_t>(i) * mat.k + tile_k * 16;
                for (int r = 0; r < 16; ++r)
                    for (int c = 0; c < 16; ++c)
                        acc[i][c] += x[r] * tile[r * 16 + c];
            }
        }
        for (int i = 0; i < m; ++i)
            std::memcpy(tout + static_cast<size_t>(i) * mat.n + tile_n * 16, acc[i], 16 * sizeof(float));
    }
}

} // namespace

void run_tiles_scalar(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1)
{
    if (mat.hb)
    {
        switch (mat.bits)
        {
            case 1: scalar_tiles<1, true>(mat, in, tout, m, tn0, tn1); return;
            case 2: scalar_tiles<2, true>(mat, in, tout, m, tn0, tn1); return;
            case 3: scalar_tiles<3, true>(mat, in, tout, m, tn0, tn1); return;
        }
        return;
    }
    switch (mat.bits)
    {
        case 1: scalar_tiles<1, false>(mat, in, tout, m, tn0, tn1); return;
        case 2: scalar_tiles<2, false>(mat, in, tout, m, tn0, tn1); return;
        case 3: scalar_tiles<3, false>(mat, in, tout, m, tn0, tn1); return;
        case 4: scalar_tiles<4, false>(mat, in, tout, m, tn0, tn1); return;
        case 5: scalar_tiles<5, false>(mat, in, tout, m, tn0, tn1); return;
        case 6: scalar_tiles<6, false>(mat, in, tout, m, tn0, tn1); return;
        case 7: scalar_tiles<7, false>(mat, in, tout, m, tn0, tn1); return;
        default: scalar_tiles<8, false>(mat, in, tout, m, tn0, tn1); return;
    }
}

} // namespace exl3_moe_cpu

#endif
