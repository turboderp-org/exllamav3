#pragma once

#include <ATen/Tensor.h>
#include <cstdint>
#include <optional>
#include <vector>

struct BC_LoopDetector
{
    static constexpr uint64_t LD_MOD = (1ULL << 61) - 1;
    static constexpr uint64_t LD_BASE = 1000003ULL;
    static constexpr double EXACT_RATE = 0.995;
    static constexpr double NEAR_EXACT_RATE = 0.97;
    static constexpr int DIVERSE_WINDOW = 256;
    static constexpr int DIVERSE_MIN = 12;
    static constexpr int PROMPT_BLOOM_BITS = 16;
    static constexpr int PROMPT_SOURCED_MIN = 4;

    struct Run
    {
        bool on = false;
        int32_t start = 0;
        int32_t p = 0;
        int32_t last = 0;
        int32_t matched = 0;
        int32_t unmatched = 0;
        int32_t sourced = 0;
        int32_t sourced_last = 0;
        bool exempt = false;
        double recent = 1.0;
    };

    // Configuration
    int k;
    int max_period;
    int min_reps;
    int min_len;
    int exact_reps;
    int exact_len;
    double tol;
    int gap;
    int max_mult;
    double min_frac;
    double min_recent;
    int lowdiv_len;
    double prompt_frac;
    int max_runs;
    int ways_pos;

    uint64_t bk;
    int max_slots;
    int max_hashes;

    // Lazy, dynamically grown k-gram hash table & rolling state
    int slots = 0;
    uint64_t mask = 0;
    std::vector<uint64_t> key;
    std::vector<int32_t> newest;
    std::vector<int32_t> pos;
    std::vector<int8_t> head;

    std::vector<uint64_t> ring;
    uint64_t h = 0;
    std::vector<uint64_t> hashes;
    std::vector<int64_t> tokens;
    int32_t t = -1;

    // Candidate runs
    std::vector<Run> runs;
    int active_runs = 0;

    // Lazy prompt Bloom filter
    bool bloom_built = false;
    bool has_pending_prompt = false;
    at::Tensor pending_tensor;
    std::vector<int64_t> pending_vec;
    std::vector<uint8_t> bloom;
    uint64_t bloom_mask = 0;

    // Output latches (-1 = not detected)
    int32_t detected_at = -1;
    int32_t period = -1;

    BC_LoopDetector
    (
        int k = 6,
        int max_period = 32768,
        int min_reps = 8,
        int min_len = 8192,
        int exact_reps = 4,
        int exact_len = 1024,
        double tol = 0.05,
        int gap = 24,
        int max_mult = 3,
        double min_frac = 0.5,
        double min_recent = 0.75,
        int lowdiv_len = 2400,
        double prompt_frac = 0.25,
        int max_runs = 8,
        int ways_pos = 4
    );

    void reset();
    void prime_tensor(const at::Tensor& prompt_ids);
    void prime_list(std::vector<int64_t> prompt_ids);
    bool feed(int64_t token);
    std::optional<int32_t> feed_many_tensor(const at::Tensor& token_ids);
    std::optional<int32_t> feed_many_list(const std::vector<int64_t>& token_ids);

    bool detected() const { return detected_at >= 0; }
    bool primed() const { return bloom_built || has_pending_prompt; }
    size_t table_bytes() const;
    size_t bloom_bytes() const { return bloom.size(); }

private:
    void ensure_tables();
    void grow_table(int32_t cur_t);
    void build_bloom();
    bool in_prompt(uint64_t kh);
    bool diverse(int32_t cur_t, int32_t p) const;
    bool is_loop(Run& run, int32_t cur_t) const;
};
