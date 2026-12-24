#include "moe_unswizzle.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#include "quant/bits_k.cuh"

// Expert weights offloaded to the CPU live in the arena in a packed trellis layout for the
// banded CPU kernels (exl3_moe_cpu_swizzle_group / exl3_moe_cpu_planar_layout): tile (kt, nt)
// at (nt / g) * tiles_k * g + kt * g + nt % g instead of kt * tiles_n + nt, and on the AVX2
// tier (g = 2) each integer tile's dwords planar-repacked (native dword w at
// 8 * (w % bits) + w / bits). Fractional tiles instead have Q = 2*bits+1 halfword planes:
// native halfword h is at 8 * ((h ^ 1) % Q) + (h ^ 1) / Q, without a byte swap.
// When experts stream back to the GPU for prefill they are staged and DMA'd verbatim, and this
// kernel restores the native order in VRAM, which is the only order the GEMM and reconstruct
// kernels read. Per (expert, kt, native 8-tile run) the run is one contiguous block in the
// native layout and g | 8/g contiguous sub-runs of g tiles in the packed one, so each block
// moves its run at VRAM bandwidth -- one read + one write, instead of tiles_k * groups
// scattered memcpys on the stager thread. group = 0 is a plain copy.

#define NUM_THREADS 128
#define MOE_NSPLIT_MAX_WORKERS 8

struct NsplitDesc
{
    int num_workers;
    int split_along_k;
    size_t w_base_b[MOE_NSPLIT_MAX_WORKERS];
    size_t w_expert_stride_b[MOE_NSPLIT_MAX_WORKERS];
    size_t w_proj_off_b[MOE_NSPLIT_MAX_WORKERS];
    int w_tile_start[MOE_NSPLIT_MAX_WORKERS];
    int w_tile_count[MOE_NSPLIT_MAX_WORKERS];
};

// Shared per-(kt, 8-tile-run) restore body: reads one native 8-tile run from `src_base` (which
// holds a [tiles_k, tiles_n] matrix in the packed layout described by group/planar) and writes it
// contiguously to `d`.
template <int Q = 0>
__device__ __forceinline__ void restore_run
(
    const uint8_t* __restrict__ src_base,
    uint4* __restrict__ d,
    const int kt,
    const int r,
    const int tiles_k,
    const int tiles_n,
    const int tile_b,
    const int group,
    const int planar
)
{
    if (!group)
    {
        const size_t src_off = ((size_t) kt * tiles_n + (size_t) r * 8) * tile_b;
        const size_t run_b = (size_t) 8 * tile_b;
        const uint4* s = reinterpret_cast<const uint4*>(src_base + src_off);
        for (int i = threadIdx.x; i < (int) (run_b / 16); i += NUM_THREADS)
            d[i] = s[i];
        return;
    }
    const size_t sub_b = (size_t) group * tile_b;
    if constexpr (Q > 0 && (Q % 2 == 0))
    {
        constexpr int bits = Q / 2;
        constexpr int wd = 8 * bits;
        constexpr int n_dw = 2 * wd;
        static_assert(n_dw <= NUM_THREADS);
        const int i = threadIdx.x;
        if (i < n_dw)
        {
            const int w = i >= wd ? i - wd : i;
            const int src_idx = (i - w) + 8 * (w % bits) + w / bits;
            #pragma unroll
            for (int s = 0; s < 4; ++s)
            {
                const size_t sub_src = ((size_t) (r * 4 + s) * tiles_k + kt) * sub_b;
                const uint32_t* ss = reinterpret_cast<const uint32_t*>(src_base + sub_src);
                uint32_t* dd = reinterpret_cast<uint32_t*>(d + (size_t) s * (sub_b / 16));
                dd[i] = ss[src_idx];
            }
        }
        return;
    }
    else
    for (int s = 0; s < 8 / group; ++s)
    {
        const size_t sub_src = ((size_t) (r * (8 / group) + s) * tiles_k + kt) * sub_b;
        uint4* sd = d + (size_t) s * (sub_b / 16);
        if (!planar)
        {
            const uint4* ss = reinterpret_cast<const uint4*>(src_base + sub_src);
            for (int i = threadIdx.x; i < (int) (sub_b / 16); i += NUM_THREADS)
                sd[i] = ss[i];
            continue;
        }
        if (tile_b % 32)
        {
            const int q = Q ? Q : tile_b / 16;
            const int wd = tile_b / 4;                  // dwords per tile (4 * q)
            const uint32_t* ss = reinterpret_cast<const uint32_t*>(src_base + sub_src);
            uint32_t* dd = reinterpret_cast<uint32_t*>(sd);
            for (int i = threadIdx.x; i < (int) (sub_b / 4); i += NUM_THREADS)
            {
                const int w = i % wd;
                const int tile0 = i - w;
                const int hl = 2 * w + 1, hh = 2 * w;
                const int pl = 8 * (hl % q) + hl / q;   // packed halfword holding the low half
                const int ph = 8 * (hh % q) + hh / q;   // ... and the high half
                const uint32_t a = ss[tile0 + (pl >> 1)];
                const uint32_t b = ss[tile0 + (ph >> 1)];
                const int sel = ((pl & 1) ? 0x0032 : 0x0010) | ((ph & 1) ? 0x7600 : 0x5400);
                dd[i] = __byte_perm(a, b, sel);
            }
            continue;
        }
        const int bits = tile_b / 32;
        const int wd = tile_b / 4;                      // dwords per tile
        const uint32_t* ss = reinterpret_cast<const uint32_t*>(src_base + sub_src);
        uint32_t* dd = reinterpret_cast<uint32_t*>(sd);
        for (int i = threadIdx.x; i < (int) (sub_b / 4); i += NUM_THREADS)
        {
            const int w = i % wd;
            dd[i] = ss[(i - w) + 8 * (w % bits) + w / bits];
        }
    }
}

// Q = 0 keeps the runtime layout; odd Q = 3/5/7 specializes fractional planar group 2,
// and even Q = 2*bits (2..16) specializes integer planar group 2.
template <int Q = 0>
__global__ __launch_bounds__(NUM_THREADS)
void moe_unswizzle_kernel
(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const size_t expert_stride_b,
    const size_t proj_off_b,
    const int tiles_k,
    const int tiles_n,
    const int runtime_tile_b,
    const int runtime_group,      // 0 (native) | 2 | 8
    const int runtime_planar      // 1: also invert planar dwords or fractional halfwords
)
{
    const int tile_b = Q ? 16 * Q : runtime_tile_b;
    const int group = Q ? 2 : runtime_group;
    const int planar = Q ? 1 : runtime_planar;
    const int runs = tiles_n / 8;
    const int kt = blockIdx.x / runs;
    const int r = blockIdx.x % runs;            // native 8-tile run index
    const size_t base = (size_t) blockIdx.y * expert_stride_b + proj_off_b;
    const size_t run_off = base + ((size_t) kt * tiles_n + (size_t) r * 8) * tile_b;
    uint4* d = reinterpret_cast<uint4*>(dst + run_off);
    restore_run<Q>(src + base, d, kt, r, tiles_k, tiles_n, tile_b, group, planar);
}

template <int Q = 0>
__global__ __launch_bounds__(NUM_THREADS)
void moe_unswizzle_nsplit_kernel
(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const size_t dst_expert_stride_b,
    const size_t dst_proj_off_b,
    const int tiles_k,
    const int tiles_n,
    const int runtime_tile_b,
    const int runtime_group,
    const int runtime_planar,
    const NsplitDesc desc
)
{
    const int tile_b = Q ? 16 * Q : runtime_tile_b;
    const int group = Q ? 2 : runtime_group;
    const int planar = Q ? 1 : runtime_planar;
    const int runs = tiles_n / 8;
    const int kt = blockIdx.x / runs;
    const int r = blockIdx.x % runs;
    const int coord = desc.split_along_k ? kt : (r * 8);
    int w = 0;
    for (int i = 0; i < desc.num_workers; ++i)
    {
        if (coord < desc.w_tile_start[i] + desc.w_tile_count[i]) { w = i; break; }
    }
    const size_t src_base = desc.w_base_b[w] + (size_t) blockIdx.y * desc.w_expert_stride_b[w] + desc.w_proj_off_b[w];
    const size_t dst_base = (size_t) blockIdx.y * dst_expert_stride_b + dst_proj_off_b;
    const size_t run_off = dst_base + ((size_t) kt * tiles_n + (size_t) r * 8) * tile_b;
    uint4* d = reinterpret_cast<uint4*>(dst + run_off);
    if (desc.split_along_k)
        restore_run<Q>(src + src_base, d, kt - desc.w_tile_start[w], r, desc.w_tile_count[w], tiles_n, tile_b, group, planar);
    else
        restore_run<Q>(src + src_base, d, kt, r - (desc.w_tile_start[w] >> 3), tiles_k, desc.w_tile_count[w], tile_b, group, planar);
}

void moe_unswizzle_trellis
(
    const at::Tensor& src,
    const at::Tensor& dst,
    int64_t num_experts,
    int64_t expert_stride_b,
    int64_t proj_off_b,
    int64_t tiles_k,
    int64_t tiles_n,
    double K,
    int64_t group,                // packed tile group of this projection (0/2/8)
    int64_t planar                // 1: planar dword / fractional halfword order to invert
)
{
    const at::cuda::OptionalCUDAGuard device_guard(src.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(src.is_cuda() && dst.is_cuda() && src.device() == dst.device(), "moe_unswizzle: tensors must share a CUDA device");
    TORCH_CHECK(src.is_contiguous() && dst.is_contiguous(), "moe_unswizzle: tensors must be contiguous");
    TORCH_CHECK(tiles_n % 8 == 0, "moe_unswizzle: tiles_n must be a multiple of 8");
    TORCH_CHECK(group == 0 || group == 2 || group == 8, "moe_unswizzle: group must be 0, 2 or 8");
    TORCH_CHECK(planar == 0 || planar == 1, "moe_unswizzle: planar must be 0 or 1");
    TORCH_CHECK(!planar || group, "moe_unswizzle: planar requires a swizzled projection");
    TORCH_CHECK(num_experts >= 0 && tiles_k >= 0 && tiles_n >= 0 && expert_stride_b >= 0 && proj_off_b >= 0,
                "moe_unswizzle: negative size or offset");
    const BitsK bk = bits_from_K((float) K);
    const int tile_b = bk.bits * 32 + (bk.half ? 16 : 0);
    TORCH_CHECK(!planar || !bk.half || group == 2,
                "moe_unswizzle: fractional planar layout requires group 2");
    TORCH_CHECK((expert_stride_b | proj_off_b) % 16 == 0, "moe_unswizzle: offsets must be 16-byte aligned");

    // No experts or no tiles: nothing to copy
    if (!num_experts || !tiles_k || !tiles_n) return;

    const int64_t proj_b = tiles_k * tiles_n * tile_b;
    const int64_t need = (num_experts - 1) * expert_stride_b + proj_off_b + proj_b;
    TORCH_CHECK(need <= (int64_t) src.numel() * src.element_size()
                && need <= (int64_t) dst.numel() * dst.element_size(), "moe_unswizzle: batch exceeds the buffers");
    dim3 grid((unsigned) (tiles_k * (tiles_n / 8)), (unsigned) num_experts);
    auto kernel = moe_unswizzle_kernel<>;
    if (planar && bk.half)
    {
        if      (bk.bits == 1) kernel = moe_unswizzle_kernel<3>;
        else if (bk.bits == 2) kernel = moe_unswizzle_kernel<5>;
        else if (bk.bits == 3) kernel = moe_unswizzle_kernel<7>;
    }
    else if (planar && !bk.half && group == 2)
    {
        switch (bk.bits)
        {
            case 1: kernel = moe_unswizzle_kernel<2>;  break;
            case 2: kernel = moe_unswizzle_kernel<4>;  break;
            case 3: kernel = moe_unswizzle_kernel<6>;  break;
            case 4: kernel = moe_unswizzle_kernel<8>;  break;
            case 5: kernel = moe_unswizzle_kernel<10>; break;
            case 6: kernel = moe_unswizzle_kernel<12>; break;
            case 7: kernel = moe_unswizzle_kernel<14>; break;
            case 8: kernel = moe_unswizzle_kernel<16>; break;
        }
    }
    kernel<<<grid, NUM_THREADS, 0, stream>>>(
        (const uint8_t*) src.data_ptr(), (uint8_t*) dst.data_ptr(),
        (size_t) expert_stride_b, (size_t) proj_off_b, (int) tiles_k, (int) tiles_n, tile_b,
        (int) group, (int) planar);
    cuda_check(cudaPeekAtLastError());
}

void moe_unswizzle_trellis_nsplit
(
    const at::Tensor& src,
    const at::Tensor& dst,
    int64_t num_experts,
    int64_t dst_expert_stride_b,
    int64_t dst_proj_off_b,
    int64_t tiles_k,
    int64_t tiles_n,
    double K,
    int64_t group,
    int64_t planar,
    bool split_along_k,
    const std::vector<int64_t>& w_base_b,
    const std::vector<int64_t>& w_expert_stride_b,
    const std::vector<int64_t>& w_proj_off_b,
    const std::vector<int64_t>& w_tile_start,
    const std::vector<int64_t>& w_tile_count
)
{
    const at::cuda::OptionalCUDAGuard device_guard(src.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(src.is_cuda() && dst.is_cuda() && src.device() == dst.device(), "moe_unswizzle_nsplit: tensors must share a CUDA device");
    TORCH_CHECK(src.is_contiguous() && dst.is_contiguous(), "moe_unswizzle_nsplit: tensors must be contiguous");
    TORCH_CHECK(tiles_n % 8 == 0, "moe_unswizzle_nsplit: tiles_n must be a multiple of 8");
    TORCH_CHECK(group == 0 || group == 2 || group == 8, "moe_unswizzle_nsplit: group must be 0, 2 or 8");
    TORCH_CHECK(planar == 0 || planar == 1, "moe_unswizzle_nsplit: planar must be 0 or 1");
    TORCH_CHECK(!planar || group, "moe_unswizzle_nsplit: planar requires a swizzled projection");
    const int64_t W = (int64_t) w_base_b.size();
    TORCH_CHECK(W >= 1 && W <= MOE_NSPLIT_MAX_WORKERS, "moe_unswizzle_nsplit: worker count out of range");
    TORCH_CHECK((int64_t) w_expert_stride_b.size() == W && (int64_t) w_proj_off_b.size() == W &&
                (int64_t) w_tile_start.size() == W && (int64_t) w_tile_count.size() == W,
                "moe_unswizzle_nsplit: per-worker descriptor lengths must match");
    const BitsK bk = bits_from_K((float) K);
    const int tile_b = bk.bits * 32 + (bk.half ? 16 : 0);
    TORCH_CHECK(!planar || !bk.half || group == 2, "moe_unswizzle_nsplit: fractional planar requires group 2");
    TORCH_CHECK((dst_expert_stride_b | dst_proj_off_b) % 16 == 0, "moe_unswizzle_nsplit: dst offsets must be 16-byte aligned");

    if (!num_experts || !tiles_k || !tiles_n) return;

    const int64_t src_bytes = (int64_t) src.numel() * src.element_size();
    const int64_t dst_bytes = (int64_t) dst.numel() * dst.element_size();
    const int64_t dst_need = (num_experts - 1) * dst_expert_stride_b + dst_proj_off_b + tiles_k * tiles_n * tile_b;
    TORCH_CHECK(dst_need <= dst_bytes, "moe_unswizzle_nsplit: batch exceeds dst buffer");

    NsplitDesc desc{};
    desc.num_workers = (int) W;
    desc.split_along_k = split_along_k ? 1 : 0;
    int64_t expected_start = 0;
    for (int64_t w = 0; w < W; ++w)
    {
        TORCH_CHECK((w_base_b[w] | w_expert_stride_b[w] | w_proj_off_b[w]) % 16 == 0,
                    "moe_unswizzle_nsplit: worker offsets must be 16-byte aligned");
        TORCH_CHECK(w_tile_start[w] == expected_start && w_tile_count[w] > 0,
                    "moe_unswizzle_nsplit: worker tile ranges must partition axis contiguously");
        if (!split_along_k)
            TORCH_CHECK((w_tile_start[w] % 8 == 0) && (w_tile_count[w] % 8 == 0),
                        "moe_unswizzle_nsplit: N-split tile ranges must be multiples of 8");
        const int64_t w_proj_b = (split_along_k ? w_tile_count[w] * tiles_n : tiles_k * w_tile_count[w]) * tile_b;
        const int64_t w_need = w_base_b[w] + (num_experts - 1) * w_expert_stride_b[w] + w_proj_off_b[w] + w_proj_b;
        TORCH_CHECK(w_need <= src_bytes, "moe_unswizzle_nsplit: worker batch exceeds src buffer");
        desc.w_base_b[w] = (size_t) w_base_b[w];
        desc.w_expert_stride_b[w] = (size_t) w_expert_stride_b[w];
        desc.w_proj_off_b[w] = (size_t) w_proj_off_b[w];
        desc.w_tile_start[w] = (int) w_tile_start[w];
        desc.w_tile_count[w] = (int) w_tile_count[w];
        expected_start += w_tile_count[w];
    }
    TORCH_CHECK(expected_start == (split_along_k ? tiles_k : tiles_n),
                "moe_unswizzle_nsplit: worker tile ranges must cover full axis");

    dim3 grid((unsigned) (tiles_k * (tiles_n / 8)), (unsigned) num_experts);
    auto kernel = moe_unswizzle_nsplit_kernel<>;
    if (planar && bk.half)
    {
        if      (bk.bits == 1) kernel = moe_unswizzle_nsplit_kernel<3>;
        else if (bk.bits == 2) kernel = moe_unswizzle_nsplit_kernel<5>;
        else if (bk.bits == 3) kernel = moe_unswizzle_nsplit_kernel<7>;
    }
    else if (planar && !bk.half && group == 2)
    {
        switch (bk.bits)
        {
            case 1: kernel = moe_unswizzle_nsplit_kernel<2>;  break;
            case 2: kernel = moe_unswizzle_nsplit_kernel<4>;  break;
            case 3: kernel = moe_unswizzle_nsplit_kernel<6>;  break;
            case 4: kernel = moe_unswizzle_nsplit_kernel<8>;  break;
            case 5: kernel = moe_unswizzle_nsplit_kernel<10>; break;
            case 6: kernel = moe_unswizzle_nsplit_kernel<12>; break;
            case 7: kernel = moe_unswizzle_nsplit_kernel<14>; break;
            case 8: kernel = moe_unswizzle_nsplit_kernel<16>; break;
        }
    }
    kernel<<<grid, NUM_THREADS, 0, stream>>>(
        (const uint8_t*) src.data_ptr(), (uint8_t*) dst.data_ptr(),
        (size_t) dst_expert_stride_b, (size_t) dst_proj_off_b, (int) tiles_k, (int) tiles_n, tile_b,
        (int) group, (int) planar, desc);
    cuda_check(cudaPeekAtLastError());
}