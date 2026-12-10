#pragma once

#include <ATen/Tensor.h>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

class NgramRowCache
{
public:
    NgramRowCache(int64_t num_rows, int64_t row_bytes, int64_t budget_bytes);
    ~NgramRowCache();

    NgramRowCache(const NgramRowCache&) = delete;
    NgramRowCache& operator=(const NgramRowCache&) = delete;

    // Look up `uids` (1D int64 CPU), copy hits directly into `out` (contiguous CPU),
    // and return (miss_idx, miss_uids) as contiguous 1D int64 CPU tensors (empty on 100% hit).
    // Raises IndexError if any uid is outside [0, num_rows).
    std::tuple<at::Tensor, at::Tensor> lookup(const at::Tensor& uids, at::Tensor out);

    // After disk gathers finish: optionally copy `miss_out` into `out[miss_idx]` and insert
    // rows into the cache (4-way LFU-victim + TinyLFU admission, or direct-indexed when full).
    void commit(
        const at::Tensor& miss_idx,
        const at::Tensor& miss_uids,
        const at::Tensor& miss_out,
        const c10::optional<at::Tensor>& out
    );

    // Filter a list of candidate row IDs down to valid [0, num_rows) IDs not currently cached.
    std::vector<int64_t> filter_uncached(const std::vector<int64_t>& uids);

    void clear();

    int64_t cap() const { return cap_; }
    int64_t row_bytes() const { return row_bytes_; }
    bool direct() const { return direct_; }
    int64_t cms_bytes() const { return (int64_t) cms_.size(); }
    int64_t total_bytes() const;
    int64_t hits() const;
    int64_t misses() const;

private:
    int64_t num_rows_ = 0;
    int64_t row_bytes_ = 0;
    int64_t cap_ = 0;
    uint32_t num_sets_ = 0;
    bool direct_ = false;
    bool use_i32_ = true;

    // 4-bit Count-Min Sketch (4 rows x cms_width_ nibbles = 2 * cms_width_ bytes) with periodic halving
    uint32_t cms_mask_ = 0;
    size_t cms_row_bytes_ = 0;
    uint64_t cms_ops_ = 0;
    uint64_t cms_decay_period_ = 0;
    std::vector<uint8_t> cms_;

    // Key/validity storage
    std::vector<uint8_t> valid_;    // direct_ == true: 1 byte/row
    std::vector<int32_t> keys32_;   // direct_ == false && use_i32_
    std::vector<int64_t> keys64_;   // direct_ == false && !use_i32_

    // Value storage allocated via malloc (lazy demand-paged on Linux, no upfront memset)
    uint8_t* vals_ = nullptr;

    mutable std::mutex mu_;
    int64_t hits_ = 0;
    int64_t misses_ = 0;

    inline uint8_t cms_get(size_t row, uint32_t idx) const;
    inline void cms_inc(size_t row, uint32_t idx);
    inline uint8_t cms_estimate(int64_t key) const;
    inline void cms_add(int64_t key);
    inline int64_t get_key(size_t slot) const;
    inline void set_key(size_t slot, int64_t key);
};

int64_t ngram_hash_cpu
(
    const at::Tensor& ids,
    int64_t seq_len,
    const at::Tensor& multipliers,
    const at::Tensor& offsets,
    const at::Tensor& sizes,
    int64_t heads_per_ngram,
    int64_t eos_token,
    at::Tensor uids,
    at::Tensor inverse,
    at::Tensor heads
);

void ngram_gather_cpu
(
    int64_t fd,
    int64_t base_offset,
    int64_t row_bytes,
    const at::Tensor& uids,
    int64_t uid_base,
    at::Tensor out
);

int64_t ngram_gather_start_cpu
(
    int64_t fd,
    int64_t base_offset,
    int64_t row_bytes,
    const at::Tensor& uids,
    int64_t uid_base,
    int64_t num_rows,
    at::Tensor out
);

void ngram_gather_wait_cpu
(
    int64_t handle
);

void ngram_dequant
(
    const at::Tensor& packed,
    int64_t K,
    const c10::optional<at::Tensor>& heads,
    const c10::optional<at::Tensor>& aux,
    at::Tensor out,
    bool rotate
);
