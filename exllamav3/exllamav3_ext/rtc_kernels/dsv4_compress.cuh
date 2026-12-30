// Self-contained NVRTC / hipRTC kernels for DeepSeek-V4 compressor & SWA ring append:
//   KERNEL_KIND == 0: dsv4_compress_windows_rtc (dynamic blockDim.x, dynamic smem)
//   KERNEL_KIND == 1: dsv4_compress_store_rtc   (256 threads)
//   KERNEL_KIND == 2: dsv4_ring_append_rtc      (256 threads)

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

#define DSV4_NUM_THREADS_STORE 256

// ---------------------------------------------------------------------------
// KERNEL_KIND == 0: dsv4_compress_windows_rtc
// ---------------------------------------------------------------------------
#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(1024)
void dsv4_compress_windows_rtc
(
    const rtc_half* __restrict__ kv_new,     // (seq, W)
    const rtc_half* __restrict__ gate_new,   // (seq, W)
    const rtc_half* __restrict__ ring_kv,    // (buf_rows, W)
    const rtc_half* __restrict__ ring_gate,  // (buf_rows, W)
    float* __restrict__ ovl,                 // (depth, 2, m, hd) or nullptr
    const float* __restrict__ ape,           // (m, W)
    const rtc_half* __restrict__ norm_w,     // (hd)
    const float eps,
    const float* __restrict__ inv_freq,      // (rd / 2)
    rtc_half* __restrict__ dest_a,           // (cap, Wa)
    rtc_half* __restrict__ dest_b,           // (cap, hd - Wa) or nullptr
    const int* __restrict__ pos_ptr,         // device position override or nullptr
    const int pos_base,
    const int seq,
    const int m,
    const int buf_rows,
    const int ovl_depth,
    const int W,
    const int hd,
    const int rd,
    const int Wa,
    const int overlap,
    const int* __restrict__ slot_ids,        // batched: (B,) state slot per job, else nullptr
    const int ring_stride,                   // batched: per-slot strides in elements
    const int ovl_stride,
    const int da_stride,
    const int db_stride,
    const int* __restrict__ pool_bt,         // paged pools: block table (one row per job), else nullptr
    const int bt_stride,                     // paged pools, batched: block table row stride
    const int epp,                           // paged pools: entries per page
    const int stage_rel                      // dest_a is per-job staging buffer [0, nw)
)
{
    extern __shared__ float sh[];            // comp[hd] + reduce[hd / 32]
    float* sh_comp = sh;
    float* sh_red = sh + hd;

    const int job = (int) blockIdx.y;
    if (slot_ids)
    {
        int slot = slot_ids[job];
        kv_new += (u64) job * (u64) seq * (u64) W;
        gate_new += (u64) job * (u64) seq * (u64) W;
        ring_kv += (u64) slot * (u64) ring_stride;
        ring_gate += (u64) slot * (u64) ring_stride;
        if (ovl) ovl += (u64) slot * (u64) ovl_stride;
        if (!pool_bt)
        {
            dest_a += (u64) (stage_rel ? job : slot) * (u64) da_stride;
            if (dest_b) dest_b += (u64) slot * (u64) db_stride;
        }
    }
    if (pool_bt) pool_bt += (u64) job * (u64) bt_stride;
    int pos0 = pos_ptr ? pos_ptr[job] : pos_base;
    int ec0 = pos0 / m;
    int nw = (pos0 + seq) / m - ec0;

    int w = (int) blockIdx.x;
    if (w >= nw) return;
    int c = (int) threadIdx.x;
    bool active = c < hd;
    int t_warps = (int) blockDim.x / 32;

    int E = overlap ? 2 * m : m;
    float mx = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int e = 0; active && e < E; ++e)
    {
        float kvv, gv;
        if (overlap && e < m && w == 0)
        {
            if (ec0 == 0) continue;
            const float* snap = ovl + (u64) ((ec0 - 1) % ovl_depth) * 2ull * (u64) m * (u64) hd;
            kvv = snap[e * hd + c];
            gv = snap[(m + e) * hd + c];
        }
        else
        {
            int abs_pos, sc;
            if (overlap && e < m)
            {
                abs_pos = (ec0 + w - 1) * m + e;
                sc = c;
            }
            else
            {
                int r = overlap ? e - m : e;
                abs_pos = (ec0 + w) * m + r;
                sc = overlap ? hd + c : c;
            }
            if (abs_pos >= pos0)
            {
                kvv = rtc_h_to_f(kv_new[(u64) (abs_pos - pos0) * (u64) W + (u64) sc]);
                gv = rtc_h_to_f(gate_new[(u64) (abs_pos - pos0) * (u64) W + (u64) sc]);
            }
            else
            {
                u64 row = (u64) (abs_pos % buf_rows) * (u64) W;
                kvv = rtc_h_to_f(ring_kv[row + (u64) sc]);
                gv = rtc_h_to_f(ring_gate[row + (u64) sc]);
            }
            gv += ape[(abs_pos % m) * W + sc];
        }
        float nm = rtc_fmaxf(mx, gv);
        float alpha = __expf(mx - nm);
        float p = __expf(gv - nm);
        l = l * alpha + p;
        acc = acc * alpha + p * kvv;
        mx = nm;
    }
    float comp = active ? acc / l : 0.0f;

    // Weighted RMS norm over the hd columns
    float sq = comp * comp;
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
        sq += rtc_shfl_down(sq, offset);
    if ((c % 32) == 0) sh_red[c / 32] = sq;
    __syncthreads();
    if (c < 32)
    {
        sq = c < t_warps ? sh_red[c] : 0.0f;
        RTC_UNROLL
        for (int offset = 16; offset > 0; offset >>= 1)
            sq += rtc_shfl_down(sq, offset);
        if (c == 0) sh_red[0] = sq;
    }
    __syncthreads();
    float rmr = rsqrtf(sh_red[0] / (float) hd + eps);
    float normed = comp * rmr * (active ? rtc_h_to_f(norm_w[c]) : 0.0f);
    if (active) sh_comp[c] = normed;
    __syncthreads();
    if (!active) return;

    // GPT-J rope on the trailing rd columns at the window position
    float out = normed;
    int c0 = hd - rd;
    if (c >= c0)
    {
        int p = (c - c0) / 2;
        float theta = inv_freq[p] * (float) ((ec0 + w) * m);
        float cs, sn;
        rtc_sincos_accurate(theta, &sn, &cs);
        float v_e = sh_comp[c0 + p * 2];
        float v_o = sh_comp[c0 + p * 2 + 1];
        out = ((c - c0) & 1) ? (v_o * cs + v_e * sn) : (v_e * cs - v_o * sn);
    }

    u64 drow = stage_rel ? (u64) w : (u64) (ec0 + w);
    if (pool_bt && !stage_rel)
        drow = (u64) pool_bt[drow / (u64) epp] * (u64) epp + drow % (u64) epp;
    if (!dest_b || c < Wa)
        dest_a[drow * (u64) Wa + (u64) c] = rtc_f_to_h(out);
    else
        dest_b[drow * (u64) (hd - Wa) + (u64) (c - Wa)] = rtc_f_to_h(out);

    // Overlap snapshot for next call (written by block 0 after its restore read)
    if (overlap && w == 0)
    {
        float* snap = ovl + (u64) ((ec0 + nw - 1) % ovl_depth) * 2ull * (u64) m * (u64) hd;
        for (int e = 0; e < m; ++e)
        {
            int abs_pos = (ec0 + nw - 1) * m + e;
            float kvv, gv;
            if (abs_pos >= pos0)
            {
                kvv = rtc_h_to_f(kv_new[(u64) (abs_pos - pos0) * (u64) W + (u64) c]);
                gv = rtc_h_to_f(gate_new[(u64) (abs_pos - pos0) * (u64) W + (u64) c]);
            }
            else
            {
                u64 row = (u64) (abs_pos % buf_rows) * (u64) W;
                kvv = rtc_h_to_f(ring_kv[row + (u64) c]);
                gv = rtc_h_to_f(ring_gate[row + (u64) c]);
            }
            snap[e * hd + c] = kvv;
            snap[(m + e) * hd + c] = gv + ape[(abs_pos % m) * W + c];
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 1: dsv4_compress_store_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 1

extern "C" __global__ __launch_bounds__(DSV4_NUM_THREADS_STORE)
void dsv4_compress_store_rtc
(
    const rtc_half* __restrict__ kv_new,     // (seq, W)
    const rtc_half* __restrict__ gate_new,   // (seq, W)
    rtc_half* __restrict__ ring_kv,          // (buf_rows, W)
    rtc_half* __restrict__ ring_gate,        // (buf_rows, W)
    const int* __restrict__ pos_ptr,
    const int pos_base,
    const int seq,
    const int buf_rows,
    const int W,
    const int j0,
    const int* __restrict__ slot_ids,
    const int ring_stride
)
{
    const int job = (int) blockIdx.y;
    if (slot_ids)
    {
        int slot = slot_ids[job];
        kv_new += (u64) job * (u64) seq * (u64) W;
        gate_new += (u64) job * (u64) seq * (u64) W;
        ring_kv += (u64) slot * (u64) ring_stride;
        ring_gate += (u64) slot * (u64) ring_stride;
    }
    int pos0 = pos_ptr ? pos_ptr[job] : pos_base;
    u64 i = (u64) blockIdx.x * DSV4_NUM_THREADS_STORE + (u64) threadIdx.x;
    u64 total = (u64) (seq - j0) * (u64) W;
    if (i >= total) return;
    int j = j0 + (int) (i / (u64) W);
    int c = (int) (i % (u64) W);
    u64 src = (u64) j * (u64) W + (u64) c;
    u64 dst = (u64) ((pos0 + j) % buf_rows) * (u64) W + (u64) c;
    ring_kv[dst] = kv_new[src];
    ring_gate[dst] = gate_new[src];
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 2: dsv4_ring_append_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 2

extern "C" __global__ __launch_bounds__(DSV4_NUM_THREADS_STORE)
void dsv4_ring_append_rtc
(
    const rtc_half* __restrict__ kv,         // (seq, D)
    rtc_half* __restrict__ ring,             // (ring_rows, D)
    const int* __restrict__ pos_ptr,
    const int* __restrict__ ring_beg_ptr,
    const int seq,
    const int D,
    const int ring_rows,
    const int* __restrict__ slot_ids,
    const int ring_stride
)
{
    const int job = (int) blockIdx.y;
    if (slot_ids)
    {
        kv += (u64) job * (u64) seq * (u64) D;
        ring += (u64) slot_ids[job] * (u64) ring_stride;
    }
    int offset = pos_ptr[job] - ring_beg_ptr[job];
    u64 i = (u64) blockIdx.x * DSV4_NUM_THREADS_STORE + (u64) threadIdx.x;
    u64 total = (u64) seq * (u64) D;
    if (i >= total) return;
    int j = (int) (i / (u64) D);
    int c = (int) (i % (u64) D);
    int row = offset + j;
    if (row < 0 || row >= ring_rows) return;
    ring[(u64) row * (u64) D + (u64) c] = kv[(u64) j * (u64) D + (u64) c];
}

#endif
