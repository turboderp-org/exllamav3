#include <cuda_fp16.h>
#include "ngram.cuh"
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <pybind11/pybind11.h>
#ifndef _WIN32
#include <unistd.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unordered_map>
#endif
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <thread>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include "util.h"
#include "util.cuh"

namespace py = pybind11;

/*

Embedding table fast path (Qwen3.8-Flash-Next PLE table, quantized token embeddings): the hot
loop stays on the CPU where the token ids already live (no device round trips), the scattered
table rows are gathered with threaded preads into a pinned staging buffer, and the trellis rows
are decoded by a memory-bound GPU kernel after one non-blocking H2D copy.

  ngram_hash_cpu:   eos-segmented n-gram hashing + global dedup: emits sorted unique table row
                    ids, the inverse map for the output gather, and each unique row's hash head.
                    Exact port of the torch reference (NGramEmbedding.compute_ngram_ids +
                    torch.unique), which the HF parity test pins down bitwise.
  ngram_gather_cpu: threaded pread of the unique rows (run-coalesced: unique ids are sorted, so
                    adjacent rows merge into single reads) into a caller buffer. This file holds
                    the Linux version; ngram_gather_win.cpp has the overlapped-ReadFile port.
  ngram_dequant:    one block per ring (an n-gram row, or one group of a token embedding row):
                    unpack the tail-biting ring bitstream, decode the mul1 codebook value per
                    element and apply the fp16 scale, then either add the per-head bias or
                    rotate the ring back and apply its sign vector. Matches dequant_rows() in
                    ngram_codec.py (fp16 codebook rounding included).

*/

#define MAX_RING_DIM 256
#define MUL1 0x83DCD12Du

int64_t ngram_hash_cpu
(
    const at::Tensor& ids,           // (bsz, ctx + seq) int64 CPU
    int64_t seq_len,
    const at::Tensor& multipliers,   // (ngram_size) int64 CPU
    const at::Tensor& offsets,       // (num_heads) int64 CPU
    const at::Tensor& sizes,         // (num_heads) int64 CPU
    int64_t heads_per_ngram,
    int64_t eos_token,
    at::Tensor uids,                 // (cap) int64 CPU out, cap >= bsz * seq * num_heads
    at::Tensor inverse,              // (bsz * seq * num_heads) int64 CPU out
    at::Tensor heads                 // (cap) int32 CPU out
)
{
    TORCH_CHECK(ids.device().is_cpu() && ids.dtype() == at::kLong && ids.is_contiguous(),
                "ngram_hash_cpu: ids must be contiguous int64 CPU");
    TORCH_CHECK(ids.dim() == 2, "ngram_hash_cpu: ids must be (bsz, ctx + seq)");
    // Host code reads and writes these through raw pointers
    for (const at::Tensor* t : std::initializer_list<const at::Tensor*> { &multipliers, &offsets, &sizes, &uids, &inverse })
        TORCH_CHECK(t->device().is_cpu() && t->dtype() == at::kLong && t->is_contiguous(),
                    "ngram_hash_cpu: multipliers, offsets, sizes, uids and inverse must be contiguous int64 CPU");
    TORCH_CHECK(heads.device().is_cpu() && heads.dtype() == at::kInt && heads.is_contiguous(),
                "ngram_hash_cpu: heads must be contiguous int32 CPU");
    int64_t bsz = ids.size(0);
    int64_t T = ids.size(1);
    int64_t ctx = T - seq_len;
    int64_t ngram_size = multipliers.numel();
    int64_t H = offsets.numel();
    TORCH_CHECK(seq_len >= 0 && ctx >= 0 && H == (ngram_size - 1) * heads_per_ngram, "ngram_hash_cpu: dims");
    TORCH_CHECK(sizes.numel() == H, "ngram_hash_cpu: sizes must have one entry per head");
    int64_t n = bsz * seq_len * H;
    TORCH_CHECK(uids.numel() >= n && inverse.numel() >= n && heads.numel() >= n,
                "ngram_hash_cpu: output buffers too small");

    const int64_t* idp = (const int64_t*) ids.data_ptr();
    const int64_t* mult = (const int64_t*) multipliers.data_ptr();
    const int64_t* offs = (const int64_t*) offsets.data_ptr();
    const int64_t* szs = (const int64_t*) sizes.data_ptr();
    int64_t* uids_p = (int64_t*) uids.data_ptr();
    int64_t* inv_p = (int64_t*) inverse.data_ptr();
    int32_t* heads_p = (int32_t*) heads.data_ptr();
    for (int64_t h = 0; h < H; ++h)
        TORCH_CHECK(szs[h] > 0, "ngram_hash_cpu: empty hash table for head ", h);
    if (!n) return 0;

    py::gil_scoped_release release;

    // Decode fast path: single position (bsz == 1, seq_len == 1) with strictly ascending,
    // disjoint per-head ranges. Every head lands in its own disjoint range in ascending order,
    // so uids are already sorted & unique (U == H), inverse[h] == h, and heads[h] == h — no
    // heap allocation, sort, or upper_bound needed.
    if (bsz == 1 && seq_len == 1)
    {
        bool disjoint = true;
        for (int64_t h = 1; h < H; ++h)
        {
            if (offs[h - 1] + szs[h - 1] > offs[h])
            {
                disjoint = false;
                break;
            }
        }
        if (disjoint)
        {
            const int64_t p = ctx;
            int64_t prev_eos = -1;
            const int64_t scan_lo = std::max<int64_t>(0, p - (ngram_size - 1));
            for (int64_t q = p - 1; q >= scan_lo; --q)
            {
                if (idp[q] == eos_token)
                {
                    prev_eos = q;
                    break;
                }
            }
            const int64_t seg_start = prev_eos + 1;
            uint64_t mixed = (uint64_t) idp[p] * (uint64_t) mult[0];
            for (int64_t s = 1; s < ngram_size; ++s)
            {
                int64_t src = (p - s >= seg_start && p - s >= 0) ? idp[p - s] : eos_token;
                mixed ^= (uint64_t) src * (uint64_t) mult[s];
                int64_t lo = (s - 1) * heads_per_ngram;
                for (int64_t h = lo; h < lo + heads_per_ngram; ++h)
                {
                    int64_t m = (int64_t) mixed % szs[h];
                    if (m < 0) m += szs[h];
                    uids_p[h] = m + offs[h];
                    inv_p[h] = h;
                    heads_p[h] = (int32_t) h;
                }
            }
            return H;
        }
    }

    struct HK { int64_t hash; int64_t idx; };
    std::vector<HK> hk((size_t) n);

    for (int64_t b = 0; b < bsz; ++b)
    {
        const int64_t* row = idp + b * T;
        int64_t prev_eos = -1;   // last eos position strictly before p
        for (int64_t p = 0; p < T; ++p)
        {
            if (p > 0 && row[p - 1] == eos_token) prev_eos = p - 1;
            if (p >= ctx)
            {
                int64_t seg_start = prev_eos + 1;
                uint64_t mixed = (uint64_t) row[p] * (uint64_t) mult[0];
                int64_t* out = inv_p + (b * seq_len + (p - ctx)) * H;
                for (int64_t s = 1; s < ngram_size; ++s)
                {
                    int64_t src = (p - s >= seg_start && p - s >= 0) ? row[p - s] : eos_token;
                    mixed ^= (uint64_t) src * (uint64_t) mult[s];
                    int64_t lo = (s - 1) * heads_per_ngram;
                    for (int64_t h = lo; h < lo + heads_per_ngram; ++h)
                    {
                        int64_t m = (int64_t) mixed % szs[h];
                        if (m < 0) m += szs[h];
                        int64_t idx = (b * seq_len + (p - ctx)) * H + h;
                        hk[(size_t) idx] = { m + offs[h], idx };
                        (void) out;
                    }
                }
            }
        }
    }

    std::sort(hk.begin(), hk.end(), [](const HK& a, const HK& b) { return a.hash < b.hash; });

    int64_t u = -1;
    int64_t last = -1;
    for (int64_t i = 0; i < n; ++i)
    {
        if (u < 0 || hk[(size_t) i].hash != last)
        {
            last = hk[(size_t) i].hash;
            uids_p[++u] = last;
            // hash head: the offsets are ascending starts of disjoint per-head ranges
            int64_t h = (int64_t) (std::upper_bound(offs, offs + H, last) - offs) - 1;
            heads_p[u] = (int32_t) h;
        }
        inv_p[hk[(size_t) i].idx] = u;
    }
    return u + 1;
}

// =================================================================================================
// NgramRowCache: bounded host RAM cache for disk-streamed RowTables
//
// Two modes, chosen automatically from budget_bytes:
//   - Direct-indexed (budget_bytes >= num_rows * (row_bytes + 1)): zero collisions, 1 byte/row valid map.
//   - 4-way set-associative LFU-victim + TinyLFU admission (4-bit Count-Min Sketch with periodic halving):
//     resists prefill/one-off scans so hot n-gram rows stay resident even at small budgets (256-512 MiB).
// Value buffer is allocated with std::malloc (no upfront memset) so OS pages commit lazily as rows fill.
// =================================================================================================

namespace
{

static inline uint64_t rc_mix64(uint64_t x)
{
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline uint32_t rc_set_hash(int64_t key, uint32_t num_sets)
{
    uint64_t u = (uint64_t) key;
    uint32_t h = (uint32_t) ((u ^ (u >> 32)) * 2654435761ULL);
    return (uint32_t) (((uint64_t) h * (uint64_t) num_sets) >> 32);
}

} // namespace

NgramRowCache::NgramRowCache(int64_t num_rows, int64_t row_bytes, int64_t budget_bytes)
    : num_rows_(num_rows), row_bytes_(row_bytes)
{
    if (num_rows <= 0 || row_bytes <= 0 || budget_bytes <= 0)
        return;

    // Direct-indexed fast path when the entire table + 1-byte valid flag fits inside budget_bytes
    if (budget_bytes / (row_bytes + 1) >= num_rows)
    {
        size_t val_bytes = (size_t) num_rows * (size_t) row_bytes;
        vals_ = (uint8_t*) std::malloc(val_bytes);
        if (!vals_)
            return;
        valid_.assign((size_t) num_rows, 0);
        direct_ = true;
        cap_ = num_rows;
        return;
    }

    // 4-way set-associative LFU-victim + TinyLFU (4-bit CMS)
    use_i32_ = (num_rows <= (int64_t) INT32_MAX);
    const int64_t key_bytes = use_i32_ ? 4 : 8;
    const int64_t set_bytes = 4 * (row_bytes + key_bytes);

    // Size 4-row 4-bit CMS (2 * width bytes) to ~6.25% of budget, power-of-2 width in [256, 8M] (512 B .. 16 MiB)
    const int64_t target_cms = budget_bytes / 16;
    uint32_t cms_width = 1u << 8;
    while ((int64_t) (cms_width << 1) * 2 <= target_cms && cms_width < (1u << 23))
        cms_width <<= 1;
    const int64_t cms_bytes = (int64_t) cms_width * 2;
    if (cms_bytes >= budget_bytes)
        return;

    const int64_t data_budget = budget_bytes - cms_bytes;
    int64_t nsets = data_budget / set_bytes;
    if (nsets > (int64_t) UINT32_MAX)
        nsets = (int64_t) UINT32_MAX;
    int64_t cap = nsets * 4;
    if (cap < 64 && cap < num_rows)
        return;
    if (nsets <= 0)
        return;

    size_t val_bytes = (size_t) cap * (size_t) row_bytes;
    vals_ = (uint8_t*) std::malloc(val_bytes);
    if (!vals_)
        return;

    cms_mask_ = cms_width - 1;
    cms_row_bytes_ = (size_t) cms_width / 2;
    cms_.assign((size_t) cms_bytes, 0);
    cms_ops_ = 0;
    cms_decay_period_ = (uint64_t) cap * 10ULL;

    if (use_i32_)
        keys32_.assign((size_t) cap, -1);
    else
        keys64_.assign((size_t) cap, -1);

    num_sets_ = (uint32_t) nsets;
    cap_ = cap;
    direct_ = false;
}

NgramRowCache::~NgramRowCache()
{
    clear();
}

void NgramRowCache::clear()
{
    std::lock_guard<std::mutex> lk(mu_);
    if (vals_)
    {
        std::free(vals_);
        vals_ = nullptr;
    }
    valid_.clear();
    valid_.shrink_to_fit();
    keys32_.clear();
    keys32_.shrink_to_fit();
    keys64_.clear();
    keys64_.shrink_to_fit();
    cms_.clear();
    cms_.shrink_to_fit();
    cap_ = 0;
    num_sets_ = 0;
    direct_ = false;
    cms_mask_ = 0;
    cms_row_bytes_ = 0;
    cms_ops_ = 0;
    cms_decay_period_ = 0;
}

int64_t NgramRowCache::total_bytes() const
{
    std::lock_guard<std::mutex> lk(mu_);
    if (!vals_ || cap_ <= 0) return 0;
    int64_t total = cap_ * row_bytes_;
    total += (int64_t) valid_.size();
    total += (int64_t) keys32_.size() * 4;
    total += (int64_t) keys64_.size() * 8;
    total += (int64_t) cms_.size();
    return total;
}

int64_t NgramRowCache::hits() const
{
    std::lock_guard<std::mutex> lk(mu_);
    return hits_;
}

int64_t NgramRowCache::misses() const
{
    std::lock_guard<std::mutex> lk(mu_);
    return misses_;
}

inline uint8_t NgramRowCache::cms_get(size_t row, uint32_t idx) const
{
    uint8_t byte = cms_[row * cms_row_bytes_ + (idx >> 1)];
    return (idx & 1u) ? (byte >> 4) : (byte & 0x0Fu);
}

inline void NgramRowCache::cms_inc(size_t row, uint32_t idx)
{
    uint8_t& byte = cms_[row * cms_row_bytes_ + (idx >> 1)];
    if (idx & 1u)
    {
        uint8_t v = byte >> 4;
        if (v < 15) byte = (uint8_t) ((byte & 0x0Fu) | ((v + 1u) << 4));
    }
    else
    {
        uint8_t v = byte & 0x0Fu;
        if (v < 15) byte = (uint8_t) ((byte & 0xF0u) | (v + 1u));
    }
}

inline uint8_t NgramRowCache::cms_estimate(int64_t key) const
{
    uint64_t h1 = rc_mix64((uint64_t) key);
    uint64_t h2 = rc_mix64((uint64_t) key ^ 0x9e3779b97f4a7c15ULL);
    uint8_t c0 = cms_get(0, (uint32_t) h1 & cms_mask_);
    uint8_t c1 = cms_get(1, (uint32_t) (h1 >> 32) & cms_mask_);
    uint8_t c2 = cms_get(2, (uint32_t) h2 & cms_mask_);
    uint8_t c3 = cms_get(3, (uint32_t) (h2 >> 32) & cms_mask_);
    return std::min(std::min(c0, c1), std::min(c2, c3));
}

inline void NgramRowCache::cms_add(int64_t key)
{
    uint64_t h1 = rc_mix64((uint64_t) key);
    uint64_t h2 = rc_mix64((uint64_t) key ^ 0x9e3779b97f4a7c15ULL);
    cms_inc(0, (uint32_t) h1 & cms_mask_);
    cms_inc(1, (uint32_t) (h1 >> 32) & cms_mask_);
    cms_inc(2, (uint32_t) h2 & cms_mask_);
    cms_inc(3, (uint32_t) (h2 >> 32) & cms_mask_);

    if (++cms_ops_ >= cms_decay_period_)
    {
        cms_ops_ = 0;
        uint64_t* p = (uint64_t*) cms_.data();
        size_t n64 = cms_.size() / 8;
        for (size_t i = 0; i < n64; ++i)
            p[i] = (p[i] >> 1) & 0x7777777777777777ULL;
    }
}

inline int64_t NgramRowCache::get_key(size_t slot) const
{
    return use_i32_ ? (int64_t) keys32_[slot] : keys64_[slot];
}

inline void NgramRowCache::set_key(size_t slot, int64_t key)
{
    if (use_i32_)
        keys32_[slot] = (int32_t) key;
    else
        keys64_[slot] = key;
}

std::tuple<at::Tensor, at::Tensor> NgramRowCache::lookup(const at::Tensor& uids, at::Tensor out)
{
    TORCH_CHECK(uids.device().is_cpu() && uids.dtype() == at::kLong && uids.dim() == 1,
                "NgramRowCache::lookup: uids must be 1D int64 CPU");
    at::Tensor uids_c = uids.is_contiguous() ? uids : uids.contiguous();
    const int64_t n = uids_c.numel();
    TORCH_CHECK(out.device().is_cpu() && out.is_contiguous() && out.dim() >= 1 && out.size(0) == n,
                "NgramRowCache::lookup: out must be contiguous CPU with size(0) == uids.numel()");

    auto long_opts = at::TensorOptions().dtype(at::kLong).device(at::kCPU);
    if (n == 0)
        return std::make_tuple(at::empty({0}, long_opts), at::empty({0}, long_opts));

    const int64_t out_rb = (int64_t) out.element_size() * (out.numel() / n);
    TORCH_CHECK(out_rb == row_bytes_,
                "NgramRowCache::lookup: out row bytes (", out_rb, ") != cache row bytes (", row_bytes_, ")");

    const int64_t* up = uids_c.data_ptr<int64_t>();
    for (int64_t i = 0; i < n; ++i)
    {
        int64_t id = up[i];
        TORCH_CHECK_INDEX(id >= 0 && id < num_rows_,
                          "Row index out of range: ", id, " not in [0, ", num_rows_, ")");
    }

    uint8_t* out_p = (uint8_t*) out.data_ptr();
    const size_t rb = (size_t) row_bytes_;

    py::gil_scoped_release release;

    // Fast stack buffers for decode-sized batches (avoids heap allocations on 100%-hit decode)
    constexpr int64_t STACK_N = 64;
    int64_t stack_idx[STACK_N];
    int64_t stack_uid[STACK_N];
    std::vector<int64_t> heap_idx;
    std::vector<int64_t> heap_uid;
    int64_t n_miss = 0;
    int64_t n_hit = 0;

    auto push_miss = [&](int64_t i, int64_t id)
    {
        if (n <= STACK_N)
        {
            stack_idx[n_miss] = i;
            stack_uid[n_miss] = id;
        }
        else
        {
            heap_idx.push_back(i);
            heap_uid.push_back(id);
        }
        ++n_miss;
    };

    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!vals_ || cap_ <= 0)
        {
            if (n > STACK_N)
            {
                heap_idx.reserve((size_t) n);
                heap_uid.reserve((size_t) n);
            }
            for (int64_t i = 0; i < n; ++i)
                push_miss(i, up[i]);
        }
        else if (direct_)
        {
            const uint8_t* vp = valid_.data();
            for (int64_t i = 0; i < n; ++i)
            {
                int64_t id = up[i];
                if (vp[(size_t) id])
                {
                    std::memcpy(out_p + (size_t) i * rb, vals_ + (size_t) id * rb, rb);
                    ++n_hit;
                }
                else
                {
                    push_miss(i, id);
                }
            }
            hits_ += n_hit;
            misses_ += n_miss;
        }
        else
        {
            const uint32_t nsets = num_sets_;
            if (use_i32_)
            {
                const int32_t* k32 = keys32_.data();
                for (int64_t i = 0; i < n; ++i)
                {
                    int64_t id = up[i];
                    cms_add(id);
                    size_t base = (size_t) rc_set_hash(id, nsets) * 4;
                    int32_t target = (int32_t) id;
                    const int32_t* kp = k32 + base;
                    if (kp[0] == target)
                    {
                        std::memcpy(out_p + (size_t) i * rb, vals_ + base * rb, rb);
                        ++n_hit;
                    }
                    else if (kp[1] == target)
                    {
                        std::memcpy(out_p + (size_t) i * rb, vals_ + (base + 1) * rb, rb);
                        ++n_hit;
                    }
                    else if (kp[2] == target)
                    {
                        std::memcpy(out_p + (size_t) i * rb, vals_ + (base + 2) * rb, rb);
                        ++n_hit;
                    }
                    else if (kp[3] == target)
                    {
                        std::memcpy(out_p + (size_t) i * rb, vals_ + (base + 3) * rb, rb);
                        ++n_hit;
                    }
                    else
                    {
                        push_miss(i, id);
                    }
                }
            }
            else
            {
                const int64_t* k64 = keys64_.data();
                for (int64_t i = 0; i < n; ++i)
                {
                    int64_t id = up[i];
                    cms_add(id);
                    size_t base = (size_t) rc_set_hash(id, nsets) * 4;
                    const int64_t* kp = k64 + base;
                    if (kp[0] == id)
                    {
                        std::memcpy(out_p + (size_t) i * rb, vals_ + base * rb, rb);
                        ++n_hit;
                    }
                    else if (kp[1] == id)
                    {
                        std::memcpy(out_p + (size_t) i * rb, vals_ + (base + 1) * rb, rb);
                        ++n_hit;
                    }
                    else if (kp[2] == id)
                    {
                        std::memcpy(out_p + (size_t) i * rb, vals_ + (base + 2) * rb, rb);
                        ++n_hit;
                    }
                    else if (kp[3] == id)
                    {
                        std::memcpy(out_p + (size_t) i * rb, vals_ + (base + 3) * rb, rb);
                        ++n_hit;
                    }
                    else
                    {
                        push_miss(i, id);
                    }
                }
            }
            hits_ += n_hit;
            misses_ += n_miss;
        }
    }

    at::Tensor miss_idx_t = at::empty({n_miss}, long_opts);
    at::Tensor miss_uid_t = at::empty({n_miss}, long_opts);
    if (n_miss > 0)
    {
        const int64_t* src_idx = (n <= STACK_N) ? stack_idx : heap_idx.data();
        const int64_t* src_uid = (n <= STACK_N) ? stack_uid : heap_uid.data();
        std::memcpy(miss_idx_t.data_ptr<int64_t>(), src_idx, (size_t) n_miss * sizeof(int64_t));
        std::memcpy(miss_uid_t.data_ptr<int64_t>(), src_uid, (size_t) n_miss * sizeof(int64_t));
    }
    return std::make_tuple(miss_idx_t, miss_uid_t);
}

void NgramRowCache::commit(
    const at::Tensor& miss_idx,
    const at::Tensor& miss_uids,
    const at::Tensor& miss_out,
    const c10::optional<at::Tensor>& out
)
{
    TORCH_CHECK(miss_idx.device().is_cpu() && miss_idx.dtype() == at::kLong && miss_idx.dim() == 1 && miss_idx.is_contiguous(),
                "NgramRowCache::commit: miss_idx must be contiguous 1D int64 CPU");
    TORCH_CHECK(miss_uids.device().is_cpu() && miss_uids.dtype() == at::kLong && miss_uids.dim() == 1 && miss_uids.is_contiguous(),
                "NgramRowCache::commit: miss_uids must be contiguous 1D int64 CPU");
    const int64_t m = miss_uids.numel();
    TORCH_CHECK(miss_idx.numel() == m, "NgramRowCache::commit: miss_idx and miss_uids length mismatch");
    if (m == 0) return;

    TORCH_CHECK(miss_out.device().is_cpu() && miss_out.is_contiguous() && miss_out.dim() >= 1 && miss_out.size(0) == m,
                "NgramRowCache::commit: miss_out must be contiguous CPU with size(0) == miss_uids.numel()");
    const int64_t m_rb = (int64_t) miss_out.element_size() * (miss_out.numel() / m);
    TORCH_CHECK(m_rb == row_bytes_,
                "NgramRowCache::commit: miss_out row bytes (", m_rb, ") != cache row bytes (", row_bytes_, ")");

    uint8_t* out_p = nullptr;
    int64_t out_n = 0;
    if (out.has_value())
    {
        const at::Tensor& ot = out.value();
        TORCH_CHECK(ot.device().is_cpu() && ot.is_contiguous() && ot.dim() >= 1,
                    "NgramRowCache::commit: out must be contiguous CPU");
        out_n = ot.size(0);
        if (out_n > 0)
        {
            const int64_t o_rb = (int64_t) ot.element_size() * (ot.numel() / out_n);
            TORCH_CHECK(o_rb == row_bytes_,
                        "NgramRowCache::commit: out row bytes (", o_rb, ") != cache row bytes (", row_bytes_, ")");
        }
        out_p = (uint8_t*) ot.data_ptr();
    }

    const int64_t* idx_p = miss_idx.data_ptr<int64_t>();
    const int64_t* up = miss_uids.data_ptr<int64_t>();
    const uint8_t* mp = (const uint8_t*) miss_out.data_ptr();
    const size_t rb = (size_t) row_bytes_;

    py::gil_scoped_release release;

    // Copy fetched rows into caller's output buffer outside the cache lock
    if (out_p)
    {
        for (int64_t j = 0; j < m; ++j)
        {
            int64_t dst = idx_p[j];
            if (dst >= 0 && dst < out_n)
                std::memcpy(out_p + (size_t) dst * rb, mp + (size_t) j * rb, rb);
        }
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (!vals_ || cap_ <= 0)
        return;

    if (direct_)
    {
        for (int64_t j = 0; j < m; ++j)
        {
            int64_t id = up[j];
            if (id < 0 || id >= num_rows_) continue;
            std::memcpy(vals_ + (size_t) id * rb, mp + (size_t) j * rb, rb);
            valid_[(size_t) id] = 1;
        }
        return;
    }

    const uint32_t nsets = num_sets_;
    for (int64_t j = 0; j < m; ++j)
    {
        int64_t id = up[j];
        if (id < 0 || id >= num_rows_) continue;
        size_t base = (size_t) rc_set_hash(id, nsets) * 4;

        bool present = false;
        size_t best_w = 0;
        uint8_t best_f = 255;
        for (size_t w = 0; w < 4; ++w)
        {
            int64_t k = get_key(base + w);
            if (k == id)
            {
                present = true;
                break;
            }
            if (k == -1)
            {
                best_w = w;
                best_f = 0;
            }
            else if (best_f > 0)
            {
                uint8_t f = cms_estimate(k);
                if (f < best_f)
                {
                    best_f = f;
                    best_w = w;
                }
            }
        }
        if (present) continue;

        if (best_f == 0 || cms_estimate(id) >= best_f)
        {
            std::memcpy(vals_ + (base + best_w) * rb, mp + (size_t) j * rb, rb);
            set_key(base + best_w, id);
        }
    }
}

std::vector<int64_t> NgramRowCache::filter_uncached(const std::vector<int64_t>& uids)
{
    std::vector<int64_t> out;
    out.reserve(uids.size());
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lk(mu_);
    if (!vals_ || cap_ <= 0)
    {
        for (int64_t id : uids)
            if (id >= 0 && id < num_rows_)
                out.push_back(id);
        return out;
    }
    if (direct_)
    {
        for (int64_t id : uids)
            if (id >= 0 && id < num_rows_ && !valid_[(size_t) id])
                out.push_back(id);
        return out;
    }
    const uint32_t nsets = num_sets_;
    for (int64_t id : uids)
    {
        if (id < 0 || id >= num_rows_) continue;
        size_t base = (size_t) rc_set_hash(id, nsets) * 4;
        bool hit = false;
        for (size_t w = 0; w < 4; ++w)
        {
            if (get_key(base + w) == id)
            {
                hit = true;
                break;
            }
        }
        if (!hit)
            out.push_back(id);
    }
    return out;
}

// Persistent gather pool. Decode-time gathers are a handful of scattered rows whose COLD
// latency dominates: they must all be in flight concurrently (a sequential loop pays one full
// disk latency per row -- measured 16 x ~78us = 1.25ms/token cold). Spawning threads per call
// would cost more than the reads, so lazily started workers pull (offset, dst, bytes) tasks
// from a queue: one task per coalesced run for small gathers, chunked run groups for prefill-
// sized ones. The pool object is intentionally leaked (never destructed) -- joining or
// destroying a static condvar at process exit deadlocks (see the stloader shutdown notes).

#ifndef _WIN32

namespace
{

// Gathers of up to this many runs try the page cache on the calling thread first
constexpr size_t GATHER_INLINE_MAX_RUNS = 64;

// Reads a cold gather keeps in flight
constexpr int GATHER_POOL_THREADS = 128;

// Linux-only read-only mmap cache for safetensors row tables: maps the same OS page cache
// that pread populates (zero extra anonymous RAM), turning warm prefill gathers of 100k+ tiny
// rows from hundreds of thousands of pread syscalls into direct user-space memcpy while
// MADV_RANDOM avoids wasteful kernel readahead on cold faults. Keyed by fd and validated
// against (st_dev, st_ino, st_size) on every lookup; shared_ptr keeps mappings alive across
// any in-flight GatherJob if an fd is closed and reused. EXL3_NGRAM_MMAP=0 disables.
struct MmapRegion
{
    const uint8_t* base = nullptr;
    size_t size = 0;
    dev_t dev = 0;
    ino_t ino = 0;
    ~MmapRegion()
    {
        if (base) munmap(const_cast<uint8_t*>(base), size);
    }
};

struct MmapCache
{
    std::mutex mx;
    std::unordered_map<int, std::shared_ptr<MmapRegion>> by_fd;

    std::shared_ptr<MmapRegion> get(int fd)
    {
        static bool enabled = []() {
            const char* e = std::getenv("EXL3_NGRAM_MMAP");
            return !e || e[0] != '0';
        }();
        if (!enabled) return nullptr;

        struct stat st {};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0)
            return nullptr;
        const size_t fsz = (size_t) st.st_size;

        {
            std::lock_guard<std::mutex> lk(mx);
            auto it = by_fd.find(fd);
            if (it != by_fd.end())
            {
                auto& r = it->second;
                if (r && r->dev == st.st_dev && r->ino == st.st_ino && r->size == fsz)
                    return r;
            }
        }

        void* p = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) return nullptr;
        madvise(p, fsz, MADV_RANDOM);

        auto reg = std::make_shared<MmapRegion>();
        reg->base = (const uint8_t*) p;
        reg->size = fsz;
        reg->dev = st.st_dev;
        reg->ino = st.st_ino;

        std::lock_guard<std::mutex> lk(mx);
        auto& slot = by_fd[fd];
        if (slot && slot->dev == st.st_dev && slot->ino == st.st_ino && slot->size == fsz)
            return slot;
        slot = reg;
        return reg;
    }
};

MmapCache* mmap_cache()
{
    static MmapCache* cache = new MmapCache();   // leaked: outlives detached GatherPool threads
    return cache;
}

static int available_cpus()
{
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0)
    {
        int n = CPU_COUNT(&set);
        if (n > 0) return n;
    }
    return 4;
}

// Probe a handful of evenly spaced runs with RWF_NOWAIT to tell whether a large prefill
// gather is already warm in the OS page cache (so we don't wake 128 threads onto 1-2 host LPs)
static bool probe_runs_warm(
    int fd,
    int64_t base_offset,
    int64_t row_bytes,
    int64_t uid_base,
    const int64_t* up,
    const std::vector<std::pair<int64_t, int64_t>>& runs
)
{
#ifdef RWF_NOWAIT
    constexpr size_t PROBE_N = 8;
    size_t n_runs = runs.size();
    if (!n_runs) return true;
    uint8_t probe_byte = 0;
    struct iovec iov { &probe_byte, 1 };
    size_t step = std::max<size_t>(1, n_runs / PROBE_N);
    for (size_t r = 0, tested = 0; r < n_runs && tested < PROBE_N; r += step, ++tested)
    {
        int64_t off = base_offset + (up[runs[r].first] - uid_base) * row_bytes;
        ssize_t got = preadv2(fd, &iov, 1, (off_t) off, RWF_NOWAIT);
        if (got != 1) return false;
    }
    return true;
#else
    return false;
#endif
}

struct GatherJob
{
    int fd;
    int64_t base_offset;
    int64_t row_bytes;
    int64_t uid_base;
    const int64_t* up;
    uint8_t* op;
    std::shared_ptr<MmapRegion> mmap_reg;
    const uint8_t* mmap_base = nullptr;
    std::vector<int64_t> uids_owned;
    std::vector<std::pair<int64_t, int64_t>> tasks;   // uid-index spans [i0, i1)
    size_t next = 0;                                  // guarded by GatherPool::mx
    size_t pending = 0;                               // guarded by done_mx
    std::atomic<bool> failed { false };
    std::mutex done_mx;
    std::condition_variable done_cv;
};

struct GatherPool
{
    std::mutex mx;
    std::condition_variable cv_work;
    std::deque<GatherJob*> jobs;
    bool started = false;

    static void read_span(GatherJob* c, int64_t i0, int64_t i1)
    {
        if (c->mmap_base)
        {
            int64_t i = i0;
            while (i < i1)
            {
                int64_t j = i + 1;
                while (j < i1 && c->up[j] == c->up[j - 1] + 1) ++j;
                int64_t off = c->base_offset + (c->up[i] - c->uid_base) * c->row_bytes;
                int64_t nbytes = (j - i) * c->row_bytes;
                std::memcpy(c->op + i * c->row_bytes, c->mmap_base + off, (size_t) nbytes);
                i = j;
            }
            return;
        }
        int64_t i = i0;
        while (i < i1)
        {
            // coalesce a run of consecutive rows into one read
            int64_t j = i + 1;
            while (j < i1 && c->up[j] == c->up[j - 1] + 1) ++j;
            int64_t off = c->base_offset + (c->up[i] - c->uid_base) * c->row_bytes;
            int64_t nbytes = (j - i) * c->row_bytes;
            int64_t pos = 0;
            while (pos < nbytes)
            {
                ssize_t got = pread(c->fd, c->op + i * c->row_bytes + pos,
                                    (size_t) (nbytes - pos), (off_t) (off + pos));
                if (got <= 0) { c->failed.store(true); return; }
                pos += got;
            }
            i = j;
        }
    }

    void worker()
    {
        std::unique_lock<std::mutex> lk(mx);
        while (true)
        {
            cv_work.wait(lk, [&] { return !jobs.empty(); });
            GatherJob* job = jobs.front();
            size_t idx = job->next++;
            auto span = job->tasks[idx];
            if (job->next >= job->tasks.size())
                jobs.pop_front();
            lk.unlock();
            read_span(job, span.first, span.second);
            {
                std::lock_guard<std::mutex> dlk(job->done_mx);
                if (--job->pending == 0)
                    job->done_cv.notify_all();
            }
            lk.lock();
        }
    }

    void submit(GatherJob* job, size_t max_workers = (size_t) GATHER_POOL_THREADS)
    {
        std::unique_lock<std::mutex> lk(mx);
        if (!started)
        {
            started = true;
            // The workers wait on the device, not the CPU: their number is the queue depth of a cold
            // gather, and NVMe arrays keep scaling well past one read in flight per core
            for (int i = 0; i < GATHER_POOL_THREADS; ++i)
                std::thread(&GatherPool::worker, this).detach();
        }
        job->next = 0;
        job->pending = job->tasks.size();
        size_t n_wake = std::min(job->tasks.size(), std::max<size_t>(1, max_workers));
        jobs.push_back(job);
        // Wake only as many workers as needed for this gather's concurrency
        if (n_wake < (size_t) GATHER_POOL_THREADS)
            for (size_t i = 0; i < n_wake; ++i) cv_work.notify_one();
        else
            cv_work.notify_all();
    }

    void drain_and_wait(GatherJob* job)
    {
        // The caller drains any unclaimed tasks too: page-cache-warm gathers (~us per read) then
        // finish in-line instead of stalling ~100us on worker wake/sleep latency, while cold
        // gathers still fan out across whichever workers wake in time
        while (true)
        {
            std::pair<int64_t, int64_t> span;
            {
                std::lock_guard<std::mutex> lk(mx);
                if (job->next >= job->tasks.size()) break;
                size_t idx = job->next++;
                span = job->tasks[idx];
                if (job->next >= job->tasks.size())
                {
                    auto it = std::find(jobs.begin(), jobs.end(), job);
                    if (it != jobs.end()) jobs.erase(it);
                }
            }
            read_span(job, span.first, span.second);
            {
                std::lock_guard<std::mutex> dlk(job->done_mx);
                if (--job->pending == 0)
                    job->done_cv.notify_all();
            }
        }
        std::unique_lock<std::mutex> dlk(job->done_mx);
        job->done_cv.wait(dlk, [&] { return job->pending == 0; });
    }

    void run(GatherJob* job, size_t max_workers = (size_t) GATHER_POOL_THREADS)
    {
        submit(job, max_workers);
        drain_and_wait(job);
    }
};

GatherPool* gather_pool()
{
    static GatherPool* pool = new GatherPool();   // leaked: see note above
    return pool;
}

static void build_tasks(
    const std::vector<std::pair<int64_t, int64_t>>& runs,
    std::vector<std::pair<int64_t, int64_t>>& tasks,
    size_t max_tasks = 4 * (size_t) GATHER_POOL_THREADS
)
{
    // One span task per run keeps every cold read in flight at once; past a few tasks per worker,
    // group whole runs into span tasks so the queue overhead stays negligible (a worker issues its
    // group's runs sequentially -- pool-width reads still in flight)
    size_t n_runs = runs.size();
    size_t group = (n_runs + max_tasks - 1) / max_tasks;
    tasks.reserve((n_runs + group - 1) / group);
    for (size_t r = 0; r < n_runs; r += group)
    {
        size_t r1 = std::min(n_runs, r + group);
        tasks.emplace_back(runs[r].first, runs[r1 - 1].first + runs[r1 - 1].second);
    }
}

static size_t prepare_large_gather(
    GatherJob* job,
    const std::vector<std::pair<int64_t, int64_t>>& runs,
    int64_t U
)
{
    size_t max_tasks = 4 * (size_t) GATHER_POOL_THREADS;
    size_t max_workers = (size_t) GATHER_POOL_THREADS;
    if (runs.size() > GATHER_INLINE_MAX_RUNS)
    {
        auto reg = mmap_cache()->get(job->fd);
        if (reg)
        {
            int64_t min_off = job->base_offset + (job->up[0] - job->uid_base) * job->row_bytes;
            int64_t max_end = job->base_offset + (job->up[U - 1] - job->uid_base + 1) * job->row_bytes;
            if (min_off >= 0 && max_end <= (int64_t) reg->size)
            {
                job->mmap_reg = std::move(reg);
                job->mmap_base = job->mmap_reg->base;
            }
        }
        if (probe_runs_warm(job->fd, job->base_offset, job->row_bytes, job->uid_base, job->up, runs))
        {
            int cpus = available_cpus();
            max_workers = (size_t) std::max(1, std::min(cpus, 8));
            max_tasks = std::max<size_t>(2, max_workers * 2);
        }
    }
    build_tasks(runs, job->tasks, max_tasks);
    return max_workers;
}

}  // namespace

void ngram_gather_cpu
(
    int64_t fd,
    int64_t base_offset,
    int64_t row_bytes,
    const at::Tensor& uids,          // (U) int64 CPU, sorted ascending
    int64_t uid_base,                // subtracted from uids (shard-local row index)
    at::Tensor out                   // (U, row_bytes / itemsize) CPU, contiguous
)
{
    TORCH_CHECK(uids.device().is_cpu() && uids.dtype() == at::kLong && uids.is_contiguous(),
                "ngram_gather_cpu: uids must be contiguous int64 CPU");
    TORCH_CHECK(out.device().is_cpu() && out.is_contiguous(), "ngram_gather_cpu: bad out");
    int64_t U = uids.numel();
    TORCH_CHECK(out.size(0) >= U && out.size(1) * out.element_size() == row_bytes,
                "ngram_gather_cpu: out shape");
    if (!U || !row_bytes) return;
    const int64_t* up = (const int64_t*) uids.data_ptr();
    uint8_t* op = (uint8_t*) out.data_ptr();

    py::gil_scoped_release release;

    GatherJob job;
    job.fd = (int) fd;
    job.base_offset = base_offset;
    job.row_bytes = row_bytes;
    job.uid_base = uid_base;
    job.up = up;
    job.op = op;

    // Coalesce consecutive rows into runs
    std::vector<std::pair<int64_t, int64_t>> runs;   // (first index, count)
    runs.reserve(64);
    for (int64_t i = 0; i < U; )
    {
        int64_t j = i + 1;
        while (j < U && up[j] == up[j - 1] + 1) ++j;
        runs.emplace_back(i, j - i);
        i = j;
    }
    size_t n_runs = runs.size();

    if (n_runs == 1)
    {
        // single contiguous read: no pool round trip
        GatherPool::read_span(&job, 0, U);
        TORCH_CHECK(!job.failed.load(), "ngram_gather_cpu: short read");
        return;
    }

    #ifdef RWF_NOWAIT
    // Decode-sized gathers: rows that are in the page cache are read on this thread, where waking the
    // pool would cost more than the reads themselves. RWF_NOWAIT makes a read that would have to wait
    // for the device return at once instead, and the runs it leaves go to the pool as before
    if (n_runs <= GATHER_INLINE_MAX_RUNS)
    {
        size_t left = 0;
        for (size_t r = 0; r < n_runs; ++r)
        {
            int64_t i = runs[r].first;
            int64_t nbytes = runs[r].second * row_bytes;
            struct iovec iov { op + i * row_bytes, (size_t) nbytes };
            ssize_t got = preadv2((int) fd, &iov, 1, (off_t) (base_offset + (up[i] - uid_base) * row_bytes), RWF_NOWAIT);
            if (got != (ssize_t) nbytes)
                runs[left++] = runs[r];
        }
        if (!left) return;
        runs.resize(left);
    }
    #endif

    size_t max_workers = prepare_large_gather(&job, runs, U);
    gather_pool()->run(&job, max_workers);
    TORCH_CHECK(!job.failed.load(), "ngram_gather_cpu: short read");
}

int64_t ngram_gather_start_cpu
(
    int64_t fd,
    int64_t base_offset,
    int64_t row_bytes,
    const at::Tensor& uids,          // (U) int64 CPU, sorted ascending
    int64_t uid_base,                // subtracted from uids (shard-local row index)
    int64_t num_rows,                // valid shard row count [uid_base, uid_base + num_rows)
    at::Tensor out                   // (U, row_bytes / itemsize) CPU, contiguous
)
{
    TORCH_CHECK(uids.device().is_cpu() && uids.dtype() == at::kLong && uids.is_contiguous(),
                "ngram_gather_start_cpu: uids must be contiguous int64 CPU");
    TORCH_CHECK(out.device().is_cpu() && out.is_contiguous(), "ngram_gather_start_cpu: bad out");
    int64_t U = uids.numel();
    TORCH_CHECK(out.size(0) >= U && out.size(1) * out.element_size() == row_bytes,
                "ngram_gather_start_cpu: out shape");
    if (!U || !row_bytes) return 0;
    const int64_t* up = (const int64_t*) uids.data_ptr();
    uint8_t* op = (uint8_t*) out.data_ptr();

    // Bounds check in C++ (avoids Python torch.aminmax dispatch per forward)
    const int64_t uid_end = uid_base + num_rows;
    for (int64_t i = 0; i < U; ++i)
    {
        TORCH_CHECK_INDEX(up[i] >= uid_base && up[i] < uid_end,
                          "ngram_gather_start_cpu: row index out of range");
    }

    py::gil_scoped_release release;

    std::vector<std::pair<int64_t, int64_t>> runs;
    runs.reserve(64);
    for (int64_t i = 0; i < U; )
    {
        int64_t j = i + 1;
        while (j < U && up[j] == up[j - 1] + 1) ++j;
        runs.emplace_back(i, j - i);
        i = j;
    }
    size_t n_runs = runs.size();

    #ifdef RWF_NOWAIT
    if (n_runs <= GATHER_INLINE_MAX_RUNS)
    {
        size_t left = 0;
        for (size_t r = 0; r < n_runs; ++r)
        {
            int64_t i = runs[r].first;
            int64_t nbytes = runs[r].second * row_bytes;
            struct iovec iov { op + i * row_bytes, (size_t) nbytes };
            ssize_t got = preadv2((int) fd, &iov, 1, (off_t) (base_offset + (up[i] - uid_base) * row_bytes), RWF_NOWAIT);
            if (got != (ssize_t) nbytes)
                runs[left++] = runs[r];
        }
        if (!left) return 0;   // all rows were page-cache warm and completed inline
        runs.resize(left);
    }
    #endif

    auto* job = new GatherJob();
    job->fd = (int) fd;
    job->base_offset = base_offset;
    job->row_bytes = row_bytes;
    job->uid_base = uid_base;
    job->uids_owned.assign(up, up + U);
    job->up = job->uids_owned.data();
    job->op = op;
    size_t max_workers = prepare_large_gather(job, runs, U);
    gather_pool()->submit(job, max_workers);
    return (int64_t) (uintptr_t) job;
}

void ngram_gather_wait_cpu(int64_t handle)
{
    if (!handle) return;
    auto* job = (GatherJob*) (uintptr_t) handle;
    bool failed = false;
    {
        py::gil_scoped_release release;
        gather_pool()->drain_and_wait(job);
        failed = job->failed.load();
        delete job;
    }
    TORCH_CHECK(!failed, "ngram_gather_wait_cpu: short read");
}

#endif  // ^ Linux (pread); the Windows version (overlapped ReadFile) is in ngram_gather_win.cpp

// The 16-bit state of position i is the (q-1) preceding K-bit symbols below its own in the
// ring: a window of q*K <= 21 bits starting at stream bit (((i - (q - 1)) mod dim) * K),
// symbols read low-to-high = positions i-(q-1) ... i, stacked into the state with position i
// in the LOW bits. Word 0 holds the scale; the window spans at most three stream words
// (two words carry 32 - off bits, which covers 21 bits only when off <= 11).
__device__ __forceinline__ float ring_decode
(
    const uint16_t* __restrict__ row,
    int i,
    int dim,
    int K,
    int words,
    float scale
)
{
    int q = (15 + K) / K;
    int p = i - (q - 1);
    if (p < 0) p += dim;
    int start = p * K;
    int off = start & 15;
    int w0 = 1 + (start >> 4);
    uint32_t win = (uint32_t) row[w0] >> off;
    if (q * K > 16 - off)
    {
        int w1 = w0 + 1;
        if (w1 >= words) w1 = 1;
        win |= (uint32_t) row[w1] << (16 - off);
        if (q * K > 32 - off)
        {
            int w2 = w1 + 1;
            if (w2 >= words) w2 = 1;
            win |= (uint32_t) row[w2] << (32 - off);
        }
    }
    uint32_t mask = (1u << K) - 1u;
    uint32_t state = 0;
    #pragma unroll 16
    for (int t = 0; t < q; ++t)
        state |= ((win >> ((q - 1 - t) * K)) & mask) << (t * K);
    state &= 0xFFFFu;

    // mul1 codebook value, rounded to fp16 like the cached table
    uint32_t prod = state * MUL1;
    float h = 1024.0f + (float) ((prod & 0xff) + ((prod >> 8) & 0xff) +
                                 ((prod >> 16) & 0xff) + ((prod >> 24) & 0xff));
    float k_inv = __half2float(__ushort_as_half(0x1eee));
    float k_bias = __half2float(__ushort_as_half(0xc931));
    return __half2float(__float2half_rn(h * k_inv + k_bias)) * scale;
}

// Decode four consecutive elements of a K == 8 ring. K is not an argument: the host dispatch
// (ngram_dequant) launches both fast kernels only under its K == 8 gate, the single source of
// truth, so a wrong K cannot reach this decoder. ring_decode stays the general path for other K.
__device__ __forceinline__ void ring_decode4
(
    const uint16_t* __restrict__ row,
    int i0,               // first of four consecutive elements, i0 % 4 == 0
    int dim,
    int words,
    float scale,
    float out4[4]
)
{
    // Element i's state is stream bytes (i-1, i) = row bytes (i+1, i+2), so with
    // w0 = row bytes (i0, i0+1), w1 = (i0+2, i0+3), w2 = (i0+4, i0+5) the four
    // (sym_{i-1}, sym_i) pairs are w0hi|w1lo, w1, w1hi|w2lo, w2. Three aligned
    // u16 loads (row stride is 2 mod 4, so u32 loads are forbidden) replace the
    // two per state of the scalar decoder; the third is the row's final word at
    // i0 == dim - 4, in range because the dispatch checked words == 1 + dim * K / 16.
    const uint32_t w0 = row[i0 >> 1], w1 = row[(i0 >> 1) + 1], w2 = row[(i0 >> 1) + 2];
    uint32_t pair[4] = { (w0 >> 8) | (w1 << 8), w1, (w1 >> 8) | (w2 << 8), w2 };
    float k_inv = __half2float(__ushort_as_half(0x1eee));
    float k_bias = __half2float(__ushort_as_half(0xc931));
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        if (i0 == 0 && j == 0)
            out4[j] = ring_decode(row, 0, dim, 8, words, scale);      // element 0's pair wraps
        else
        {
            uint32_t p = pair[j] & 0xffffu;
            uint32_t state = ((p & 0xffu) << 8) | (p >> 8);   // sym_i in the low byte
            uint32_t prod = state * MUL1;
            float h = 1024.0f + (float) ((prod & 0xff) + ((prod >> 8) & 0xff) +
                                         ((prod >> 16) & 0xff) + ((prod >> 24) & 0xff));
            out4[j] = __half2float(__float2half_rn(h * k_inv + k_bias)) * scale;
        }
    }
}

// dim == 256 rotated rings (token embedding groups), K == 8: 64 lanes x float4.
// H-256 keeps the generic kernel's stage order and pairing (s = 1, 2, ..., 128,
// element with the bit set gets old[lo] - old[hi]): s = 1, 2 on the lane's four
// registers, s = 4..64 as component shuffles (distance s >> 2), s = 128 as one
// smem round trip, so the result is bit-exact with the generic kernel.
__global__ __launch_bounds__(64)
void ngram_dequant_rot4
(
    const int16_t* __restrict__ packed,
    const int32_t* __restrict__ heads,
    const half* __restrict__ aux,
    void* __restrict__ out,
    const int words,
    const int num_heads,
    const bool f32
)
{
    const int r = blockIdx.x;
    const int i = threadIdx.x;
    const uint16_t* row = (const uint16_t*) packed + (size_t) r * words;
    const float scale = __half2float(__ushort_as_half(row[0]));
    float v[4];
    ring_decode4(row, 4 * i, 256, words, scale, v);

    float a[4] = { 0.0f };
    if (aux)
    {
        // issue #525 bound as in the generic kernel
        int head = heads ? heads[r] : r % num_heads;
        head = max(0, min(head, num_heads - 1));
        const half* ar = aux + (size_t) head * 256;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            a[j] = __half2float(ar[4 * i + j]);
    }

    {   // s = 1
        float t0 = v[0] + v[1], t1 = v[0] - v[1];
        float t2 = v[2] + v[3], t3 = v[2] - v[3];
        v[0] = t0; v[1] = t1; v[2] = t2; v[3] = t3;
    }
    {   // s = 2
        float t0 = v[0] + v[2], t2 = v[0] - v[2];
        float t1 = v[1] + v[3], t3 = v[1] - v[3];
        v[0] = t0; v[1] = t1; v[2] = t2; v[3] = t3;
    }
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1)     // s = 4, 8, 16, 32, 64
    {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            float o = __shfl_xor_sync(0xffffffffu, v[j], d);
            v[j] = (i & d) ? o - v[j] : v[j] + o;
        }
    }
    __shared__ float4 sf[64];             // s = 128: across the two warps
    sf[i] = make_float4(v[0], v[1], v[2], v[3]);
    __syncthreads();
    const float4 p = sf[i ^ 32];
    if (i < 32)
    {
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    else
    {
        v[0] = p.x - v[0]; v[1] = p.y - v[1]; v[2] = p.z - v[2]; v[3] = p.w - v[3];
    }

    const float norm = 1.0f / sqrtf(256.0f);
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        v[j] = aux ? v[j] * norm * a[j] : v[j] * norm;

    if (f32)
        ((float4*) out)[(size_t) r * 64 + i] = make_float4(v[0], v[1], v[2], v[3]);
    else
    {
        union { uint2 u; half h[4]; } pk;
        pk.h[0] = __float2half_rn(v[0]); pk.h[1] = __float2half_rn(v[1]);
        pk.h[2] = __float2half_rn(v[2]); pk.h[3] = __float2half_rn(v[3]);
        ((uint2*) out)[(size_t) r * 64 + i] = pk.u;
    }
}

// dim == 160 non-rotated rings (PLE rows) with per-head bias, K == 8, fp16 out:
// grid-striding over U * 40 lanes of four consecutive elements. Same decode as
// the generic kernel, same bias add in fp32, so bit-exact with it.
__global__ __launch_bounds__(256)
void ngram_dequant_bias4
(
    const int16_t* __restrict__ packed,
    const int32_t* __restrict__ heads,
    const half* __restrict__ aux,
    half* __restrict__ out,
    const int U,
    const int words,
    const int num_heads
)
{
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < U * 40; idx += gridDim.x * blockDim.x)
    {
        const int r = idx / 40;
        const int l = idx - r * 40;
        const int i0 = 4 * l;
        const uint16_t* row = (const uint16_t*) packed + (size_t) r * words;
        float v[4];
        ring_decode4(row, i0, 160, words, __half2float(__ushort_as_half(row[0])), v);

        float a[4] = { 0.0f };
        if (aux)
        {
            int head = heads ? heads[r] : r % num_heads;
            head = max(0, min(head, num_heads - 1));
            const half* ar = aux + (size_t) head * 160;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                a[j] = __half2float(ar[i0 + j]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            v[j] += a[j];
        union { uint2 u; half h[4]; } pk;
        pk.h[0] = __float2half_rn(v[0]); pk.h[1] = __float2half_rn(v[1]);
        pk.h[2] = __float2half_rn(v[2]); pk.h[3] = __float2half_rn(v[3]);
        ((uint2*) out)[(size_t) r * 40 + l] = pk.u;
    }
}

__global__ __launch_bounds__(MAX_RING_DIM)
void ngram_dequant_kernel
(
    const int16_t* __restrict__ packed,   // (U, 1 + dim * K / 16)
    const int32_t* __restrict__ heads,    // (U) row of aux per ring, or null for ring index mod num_heads
    const half* __restrict__ aux,         // (num_heads, dim) bias, or signs when rotating; may be null
    void* __restrict__ out,               // (U, dim), half or float: element type must match f32
    const int K,
    const int words,                      // 1 + dim * K / 16
    const int num_heads,
    const bool rotate,
    const bool f32
)
{
    const int r = blockIdx.x;
    const int i = threadIdx.x;
    const int dim = blockDim.x;
    const uint16_t* row = (const uint16_t*) packed + (size_t) r * words;
    float v = ring_decode(row, i, dim, K, words, __half2float(__ushort_as_half(row[0])));

    float a = 0.0f;
    if (aux)
    {
        // The loader validates the bias row count against the head count; the bound here keeps a
        // bad head id from reading outside aux regardless (issue #525)
        int head = heads ? heads[r] : r % num_heads;
        head = max(0, min(head, num_heads - 1));
        a = __half2float(aux[(size_t) head * dim + i]);
    }

    if (rotate)
    {
        __shared__ float sf[MAX_RING_DIM];
        if (dim >= 32)
        {
            // Walsh-Hadamard, stage order s = 1, 2, 4, ..., dim/2: inside each warp the stages
            // up to s = 16 run on shuffles (no smem, no syncs); across the warps, one smem
            // round trip exchanges the warp results and a register butterfly per lane finishes
            // the remaining stages. Same op order and pairing as the torch reference, so the
            // result is bit-exact with it (and with the older smem butterfly below).
            const int lane = i & 31;
            #pragma unroll
            for (int s = 1; s < 32; s <<= 1)
            {
                float o = __shfl_xor_sync(0xffffffffu, v, s);
                v = (lane & s) ? o - v : v + o;
            }
            const int w = dim >> 5;
            if (w > 1)
            {
                sf[i] = v;
                __syncthreads();
                float w0 = sf[lane], w1 = sf[32 + lane], w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0, w7 = 0;
                if (w >= 4)
                {
                    w2 = sf[64 + lane];
                    w3 = sf[96 + lane];
                }
                if (w >= 8)
                {
                    w4 = sf[128 + lane];
                    w5 = sf[160 + lane];
                    w6 = sf[192 + lane];
                    w7 = sf[224 + lane];
                }
                { float t = w1; w1 = w0 - t; w0 = w0 + t; }
                if (w >= 4)
                {
                    { float t = w3; w3 = w2 - t; w2 = w2 + t; }
                    { float t = w5; w5 = w4 - t; w4 = w4 + t; }
                    { float t = w7; w7 = w6 - t; w6 = w6 + t; }
                    { float t = w2; w2 = w0 - t; w0 = w0 + t; }
                    { float t = w3; w3 = w1 - t; w1 = w1 + t; }
                    { float t = w6; w6 = w4 - t; w4 = w4 + t; }
                    { float t = w7; w7 = w5 - t; w5 = w5 + t; }
                    if (w >= 8)
                    {
                        { float t = w4; w4 = w0 - t; w0 = w0 + t; }
                        { float t = w5; w5 = w1 - t; w1 = w1 + t; }
                        { float t = w6; w6 = w2 - t; w2 = w2 + t; }
                        { float t = w7; w7 = w3 - t; w3 = w3 + t; }
                    }
                }
                const int warp = i >> 5;
                v = (w == 2) ? (warp ? w1 : w0)
                    : (warp == 0 ? w0 : warp == 1 ? w1 : warp == 2 ? w2 : warp == 3 ? w3 :
                       warp == 4 ? w4 : warp == 5 ? w5 : warp == 6 ? w6 : w7);
            }
        }
        else
        {
            // Rings below one warp (dim = 16) keep the smem butterfly
            sf[i] = v;
            __syncthreads();
            for (int s = 1; s < dim; s <<= 1)
            {
                float lo = sf[i & ~s];
                float hi = sf[i | s];
                __syncthreads();
                sf[i] = (i & s) ? lo - hi : lo + hi;
                __syncthreads();
            }
            v = sf[i];
        }
        v *= (1.0f / sqrtf((float) dim));
        if (aux) v *= a;
    }
    else v += a;

    if (f32)
        ((float*) out)[(size_t) r * dim + i] = v;
    else
        ((half*) out)[(size_t) r * dim + i] = __float2half_rn(v);
}

void ngram_dequant
(
    const at::Tensor& packed,                   // (U, 1 + dim * K / 16) int16 CUDA
    int64_t K,
    const c10::optional<at::Tensor>& heads,     // (U) int32 CUDA
    const c10::optional<at::Tensor>& aux,       // (num_heads, dim) half CUDA
    at::Tensor out,                             // (U, dim) half or float CUDA
    bool rotate
)
{
    const at::cuda::OptionalCUDAGuard device_guard(packed.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(packed, kShort);
    TORCH_CHECK(out.scalar_type() == at::kHalf || out.scalar_type() == at::kFloat, "ngram_dequant: out must be half or float");
    TORCH_CHECK(packed.is_contiguous() && out.is_contiguous(), "ngram_dequant: contiguous inputs required");
    int64_t U = packed.size(0);
    int words = (int) packed.size(1);
    int dim = (int) out.size(1);
    TORCH_CHECK(1 <= K && K <= 8 && words == 1 + dim * (int) K / 16, "ngram_dequant: bad K/words");
    TORCH_CHECK(dim <= MAX_RING_DIM && dim % 16 == 0 && out.size(0) >= U, "ngram_dequant: shapes");
    TORCH_CHECK(!rotate || (dim & (dim - 1)) == 0, "ngram_dequant: rotation needs a power of two");
    if (heads)
    {
        TORCH_CHECK_DTYPE((*heads), kInt);
        TORCH_CHECK(aux && heads->is_contiguous() && heads->numel() >= U, "ngram_dequant: heads");
    }
    if (aux)
    {
        TORCH_CHECK_DTYPE((*aux), kHalf);
        TORCH_CHECK(aux->is_contiguous() && aux->dim() == 2 && aux->size(1) == dim, "ngram_dequant: aux shape");
        TORCH_CHECK(!U || aux->size(0) > 0, "ngram_dequant: aux is empty");
    }
    if (!U || !dim) return;

    const bool f32 = out.scalar_type() == at::kFloat;
    const int16_t* packed_ptr = (const int16_t*) packed.data_ptr();
    const int32_t* heads_ptr = heads ? (const int32_t*) heads->data_ptr() : nullptr;
    const half* aux_ptr = aux ? (const half*) aux->data_ptr() : nullptr;
    const int heads_per_row = aux ? (int) aux->size(0) : 1;

    if (K == 8 && rotate && dim == 256)
        ngram_dequant_rot4<<<(unsigned int) U, 64, 0, stream>>>
        (
            packed_ptr, heads_ptr, aux_ptr, out.data_ptr(),
            words, heads_per_row, f32
        );
    else if (K == 8 && !rotate && !f32 && dim == 160)
        ngram_dequant_bias4<<<((unsigned int) U * 40 + 255) / 256, 256, 0, stream>>>
        (
            packed_ptr, heads_ptr, aux_ptr, (half*) out.data_ptr(),
            (int) U, words, heads_per_row
        );
    else
        ngram_dequant_kernel<<<(unsigned int) U, dim, 0, stream>>>
        (
            packed_ptr, heads_ptr, aux_ptr, out.data_ptr(),
            (int) K, words, heads_per_row, rotate, f32
        );
    cuda_check(cudaPeekAtLastError());
}
