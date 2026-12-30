// Self-contained NVRTC kernel for Turing (sm_75+) Flash-Attention forward, head_dim 256 (CUDA only):
//   fa75_rtc

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#define FA75_HD 256
#define FA75_BM 64
#define FA75_BN 16
#define FA75_NWARPS 4
#define FA75_NTHREADS (FA75_NWARPS * 32)
#define FA75_ROW_CHUNKS (FA75_HD / 8)
#define FA75_QH_OFF 16384

RTC_INLINE u32 fa75_tile_off(int r, int c) { return (u32) ((r * FA75_ROW_CHUNKS + (c ^ (r & 7))) * 16); }
RTC_INLINE u32 fa75_qh_off(int r, int c)   { return (u32) (FA75_QH_OFF + (r * 16 + (c ^ (r & 7))) * 16); }
RTC_INLINE u32 fa75_ql_off(int r, int c)   { return (u32) ((r * 16 + (c ^ (r & 7))) * 16); }

RTC_INLINE void fa75_mma1688(float* c, u32 a0, u32 a1, u32 b)
{
#if !RTC_ROCM && (RTC_SM >= 750)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b));
#else
    (void) c; (void) a0; (void) a1; (void) b;
#endif
}

RTC_INLINE void fa75_mma1688h(u32* c, u32 a0, u32 a1, u32 b)
{
#if !RTC_ROCM && (RTC_SM >= 750)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a0), "r"(a1), "r"(b));
#else
    (void) c; (void) a0; (void) a1; (void) b;
#endif
}

RTC_INLINE void fa75_ldsm_x4(u32* r, u32 saddr)
{
#if !RTC_ROCM && (RTC_SM >= 750)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr));
#else
    (void) r; (void) saddr;
#endif
}

RTC_INLINE void fa75_ldsm_x4_t(u32* r, u32 saddr)
{
#if !RTC_ROCM && (RTC_SM >= 750)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr));
#else
    (void) r; (void) saddr;
#endif
}

RTC_INLINE u32 fa75_pack_h2(float a, float b)
{
    return rtc_f2_to_h2(a, b).raw;
}

extern "C" __global__ __launch_bounds__(FA75_NTHREADS, 2)
void fa75_rtc
(
    const rtc_half* __restrict__ q, i64 q_row, i64 q_head,
    const rtc_half* __restrict__ k, i64 k_row, i64 k_head,
    const rtc_half* __restrict__ v, i64 v_row, i64 v_head,
    rtc_half* __restrict__ o,
    float* __restrict__ po, float* __restrict__ pml, int n_bh, int bh0, int resume,
    int Tq, int Tkv, int Hq, int Hkv,
    float scale_log2, int causal, int offs
)
{
#if !RTC_ROCM && (RTC_SM >= 750)
    __shared__ __align__(128) u8 sm[FA75_BM * FA75_HD * 2];
    const u32 sbase = (u32) __cvta_generic_to_shared(sm);
    const u32 sK = sbase, sV = sbase + (u32) (FA75_BN * FA75_HD * 2);

    const int t_id = (int) threadIdx.x;
    const int warp = t_id >> 5;
    const int lane = t_id & 31;
    const int gq = lane >> 2;
    const int cq = lane & 3;
    const int lr = lane & 7;
    const int lm = lane >> 3;

    const int m_tile = (int) gridDim.x - 1 - (int) blockIdx.x;
    const int hq = (int) blockIdx.y;
    const int hk = hq / (Hq / Hkv);
    const int m0 = m_tile * FA75_BM;
    const int slot = m_tile * n_bh + bh0 + hq;

    const rtc_half* q_ = q + (i64) hq * q_head;
    const rtc_half* k_ = k + (i64) hk * k_head;
    const rtc_half* v_ = v + (i64) hk * v_head;

    u32 qf[FA75_HD / 16][2];
    {
        RTC_UNROLL
        for (int j = 0; j < (FA75_BM * FA75_ROW_CHUNKS) / FA75_NTHREADS; ++j)
        {
            int idx = t_id + j * FA75_NTHREADS;
            int r = idx / FA75_ROW_CHUNKS, c = idx % FA75_ROW_CHUNKS;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (m0 + r < Tq) val = *(const uint4*) (q_ + (i64) (m0 + r) * q_row + c * 8);
            if (c < FA75_ROW_CHUNKS / 2) *(uint4*) (sm + fa75_ql_off(r, c)) = val;
            else *(uint4*) (sm + fa75_qh_off(r, c - FA75_ROW_CHUNKS / 2)) = val;
        }
        __syncthreads();
        RTC_UNROLL
        for (int kk = 0; kk < FA75_HD / 16; kk += 2)
        {
            u32 r4[4];
            int row = 16 * warp + lr + (lm & 1) * 8;
            fa75_ldsm_x4(r4, sbase + fa75_ql_off(row, kk + (lm >> 1)));
            qf[kk][0] = r4[0]; qf[kk][1] = r4[1];
            qf[kk + 1][0] = r4[2]; qf[kk + 1][1] = r4[3];
        }
        __syncthreads();
    }

    float oacc[FA75_HD / 8][4];
    RTC_UNROLL
    for (int dn = 0; dn < FA75_HD / 8; ++dn)
        RTC_UNROLL
        for (int i = 0; i < 4; ++i) oacc[dn][i] = 0.0f;
    float mrow[2] = { -1e30f, -1e30f };
    float lrow[2] = { 0.0f, 0.0f };

    if (resume != 0)
    {
        const float* pr = po + ((i64) (slot * FA75_BM + 16 * warp + gq) * FA75_HD + 2 * cq);
        const float* pl = pml + (i64) (slot * FA75_BM + 16 * warp + gq) * 2;
        RTC_UNROLL
        for (int dn = 0; dn < FA75_HD / 8; ++dn)
        {
            oacc[dn][0] = pr[8 * dn];
            oacc[dn][1] = pr[8 * dn + 1];
            oacc[dn][2] = pr[8 * dn + 8 * FA75_HD];
            oacc[dn][3] = pr[8 * dn + 8 * FA75_HD + 1];
        }
        mrow[0] = pl[0]; lrow[0] = pl[1] * 0.25f;
        mrow[1] = pl[16]; lrow[1] = pl[17] * 0.25f;
    }

    const int row0 = m0 + 16 * warp + gq;
    int kv_end = causal ? RTC_MIN(Tkv, m0 + FA75_BM - 1 + offs + 1) : Tkv;
    kv_end = RTC_MAX(kv_end, 0);
    const int n_tiles = (kv_end + FA75_BN - 1) / FA75_BN;

    auto load_tile = [&](const rtc_half* src, i64 row_stride, int n0, uint4* reg)
    {
        RTC_UNROLL
        for (int j = 0; j < (FA75_BN * FA75_ROW_CHUNKS) / FA75_NTHREADS; ++j)
        {
            int idx = t_id + j * FA75_NTHREADS;
            int r = idx / FA75_ROW_CHUNKS, c = idx % FA75_ROW_CHUNKS;
            reg[j] = n0 + r < Tkv ? *(const uint4*) (src + (i64) (n0 + r) * row_stride + c * 8) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_tile = [&](u32 off, const uint4* reg)
    {
        RTC_UNROLL
        for (int j = 0; j < (FA75_BN * FA75_ROW_CHUNKS) / FA75_NTHREADS; ++j)
        {
            int idx = t_id + j * FA75_NTHREADS;
            int r = idx / FA75_ROW_CHUNKS, c = idx % FA75_ROW_CHUNKS;
            *(uint4*) (sm + off + fa75_tile_off(r, c)) = reg[j];
        }
    };

    uint4 stage[(FA75_BN * FA75_ROW_CHUNKS) / FA75_NTHREADS];
    if (n_tiles > 0)
    {
        load_tile(k_, k_row, 0, stage);
        store_tile(0u, stage);
    }
    __syncthreads();

    for (int kt = 0; kt < n_tiles; ++kt)
    {
        const int n0 = kt * FA75_BN;
        load_tile(v_, v_row, n0, stage);

        float s[2][4];
        RTC_UNROLL
        for (int nt = 0; nt < 2; ++nt)
            RTC_UNROLL
            for (int i = 0; i < 4; ++i) s[nt][i] = 0.0f;
        RTC_UNROLL
        for (int kk = 0; kk < FA75_HD / 8; kk += 2)
        {
            u32 b[4];
            fa75_ldsm_x4(b, sK + fa75_tile_off(8 * (lm & 1) + lr, kk + (lm >> 1)));
            u32 a[4];
            if (kk < FA75_HD / 16)
            {
                a[0] = qf[kk][0]; a[1] = qf[kk][1]; a[2] = qf[kk + 1][0]; a[3] = qf[kk + 1][1];
            }
            else
            {
                fa75_ldsm_x4(a, sbase + fa75_qh_off(16 * warp + lr + (lm & 1) * 8, kk - FA75_HD / 16 + (lm >> 1)));
            }
            fa75_mma1688(s[0], a[0], a[1], b[0]);
            fa75_mma1688(s[1], a[0], a[1], b[1]);
            fa75_mma1688(s[0], a[2], a[3], b[2]);
            fa75_mma1688(s[1], a[2], a[3], b[3]);
        }
        store_tile((u32) (FA75_BN * FA75_HD * 2), stage);

        const bool more = kt + 1 < n_tiles;
        if (more) load_tile(k_, k_row, n0 + FA75_BN, stage);

        const bool need_mask = (n0 + FA75_BN > Tkv) || (causal && n0 + FA75_BN - 1 > m0 + 16 * warp + offs);
        RTC_UNROLL
        for (int hh = 0; hh < 2; ++hh)
        {
            const int row = row0 + hh * 8;
            float mx = -1e30f;
            RTC_UNROLL
            for (int nt = 0; nt < 2; ++nt)
                RTC_UNROLL
                for (int e = 0; e < 2; ++e)
                {
                    float x = s[nt][2 * hh + e] * scale_log2;
                    if (need_mask)
                    {
                        int key = n0 + 8 * nt + 2 * cq + e;
                        if (key >= Tkv || (causal && key > row + offs)) x = -1e30f;
                    }
                    s[nt][2 * hh + e] = x;
                    mx = rtc_fmaxf(mx, x);
                }
            mx = rtc_fmaxf(mx, rtc_shfl_xor(mx, 1));
            mx = rtc_fmaxf(mx, rtc_shfl_xor(mx, 2));
            const float m_new = rtc_fmaxf(mrow[hh], mx);
            const float alpha = exp2f(mrow[hh] - m_new);
            mrow[hh] = m_new;
            float sum = 0.0f;
            RTC_UNROLL
            for (int nt = 0; nt < 2; ++nt)
                RTC_UNROLL
                for (int e = 0; e < 2; ++e)
                {
                    float p = exp2f(s[nt][2 * hh + e] - m_new);
                    s[nt][2 * hh + e] = p;
                    sum += p;
                }
            lrow[hh] = lrow[hh] * alpha + sum;
            RTC_UNROLL
            for (int dn = 0; dn < FA75_HD / 8; ++dn)
            {
                oacc[dn][2 * hh] *= alpha;
                oacc[dn][2 * hh + 1] *= alpha;
            }
        }
        __syncthreads();

        u32 pa[FA75_BN / 8][2];
        RTC_UNROLL
        for (int j = 0; j < FA75_BN / 8; ++j)
        {
            pa[j][0] = fa75_pack_h2(s[j][0], s[j][1]);
            pa[j][1] = fa75_pack_h2(s[j][2], s[j][3]);
        }
        RTC_UNROLL
        for (int dn = 0; dn < FA75_HD / 8; dn += 4)
        {
            u32 t[4][2] = {};
            RTC_UNROLL
            for (int j = 0; j < FA75_BN / 8; ++j)
            {
                u32 b[4];
                fa75_ldsm_x4_t(b, sV + fa75_tile_off(8 * j + lr, dn + lm));
                RTC_UNROLL
                for (int x = 0; x < 4; ++x) fa75_mma1688h(t[x], pa[j][0], pa[j][1], b[x]);
            }
            RTC_UNROLL
            for (int x = 0; x < 4; ++x)
            {
                float2 lo = rtc_h2_to_f2(rtc_h2_from_u32(t[x][0]));
                float2 hi = rtc_h2_to_f2(rtc_h2_from_u32(t[x][1]));
                oacc[dn + x][0] += lo.x; oacc[dn + x][1] += lo.y;
                oacc[dn + x][2] += hi.x; oacc[dn + x][3] += hi.y;
            }
        }
        if (more) store_tile(0u, stage);
        __syncthreads();
    }

    RTC_UNROLL
    for (int hh = 0; hh < 2; ++hh)
    {
        float l = lrow[hh];
        l += rtc_shfl_xor(l, 1);
        l += rtc_shfl_xor(l, 2);
        const int row = row0 + hh * 8;
        if (row < Tq)
        {
            if (po == nullptr)
            {
                const float inv = l > 0.0f ? 1.0f / l : 0.0f;
                rtc_half* o_ = o + ((i64) row * Hq + hq) * FA75_HD;
                RTC_UNROLL
                for (int dn = 0; dn < FA75_HD / 8; ++dn)
                    *(u32*) (o_ + 8 * dn + 2 * cq) = fa75_pack_h2(oacc[dn][2 * hh] * inv, oacc[dn][2 * hh + 1] * inv);
            }
            else
            {
                float* po_ = po + ((i64) (slot * FA75_BM + 16 * warp + gq + hh * 8) * FA75_HD + 2 * cq);
                RTC_UNROLL
                for (int dn = 0; dn < FA75_HD / 8; ++dn)
                {
                    po_[8 * dn] = oacc[dn][2 * hh];
                    po_[8 * dn + 1] = oacc[dn][2 * hh + 1];
                }
                float* pl_ = pml + (i64) (slot * FA75_BM + 16 * warp + gq + hh * 8) * 2;
                pl_[0] = mrow[hh];
                pl_[1] = l;
            }
        }
    }
#else
    (void) q; (void) q_row; (void) q_head;
    (void) k; (void) k_row; (void) k_head;
    (void) v; (void) v_row; (void) v_head;
    (void) o; (void) po; (void) pml; (void) n_bh; (void) bh0; (void) resume;
    (void) Tq; (void) Tkv; (void) Hq; (void) Hkv;
    (void) scale_log2; (void) causal; (void) offs;
#endif
}
