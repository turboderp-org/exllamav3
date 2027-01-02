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
        double tau = 32.0;
        int32_t lo1 = 0, w1 = 0;
        int32_t lo2 = 0, w2 = 0;
        int32_t lo3 = 0, w3 = 0;
    };

    // Compact 32-byte 2-way bucket for the default ways_pos == 4 configuration.
    // Adjacent pair (b, b + 1) occupies 64 bytes (one cache line), turning each
    // lookup + LRU check + position update from 4 cache-line touches into 1.
    // newest_head packs (head << 30) | (newest + 1), where 0 denotes an empty slot.
    struct Bucket4
    {
        uint64_t key;
        int32_t pos[4];
        uint32_t newest_head;
    };
    static_assert(sizeof(Bucket4) == 32, "Bucket4 must be 32 bytes");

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
    bool use_bucket4 = false;
    std::vector<Bucket4> buckets4;
    std::vector<uint64_t> key;
    std::vector<int32_t> newest;
    std::vector<int32_t> pos;
    std::vector<int8_t> head;

    std::vector<uint64_t> ring;
    int ring_pos = 0;
    uint64_t h = 0;
    std::vector<uint64_t> hashes;
    int32_t h_write = 0;
    std::vector<int64_t> tokens;
    int32_t t = -1;

    // Candidate runs + compact SoA bounds for vectorizable range checks
    std::vector<Run> runs;
    int active_runs = 0;

    static constexpr int INLINE_ACT_CAP = 16;
    int act_cap = INLINE_ACT_CAP;
    int32_t act_r_buf[INLINE_ACT_CAP] = {};
    int32_t act_p_buf[INLINE_ACT_CAP] = {};
    int32_t act_lo1_buf[INLINE_ACT_CAP] = {};
    int32_t act_w1_buf[INLINE_ACT_CAP] = {};
    int32_t act_lo2_buf[INLINE_ACT_CAP] = {};
    int32_t act_w2_buf[INLINE_ACT_CAP] = {};
    int32_t act_lo3_buf[INLINE_ACT_CAP] = {};
    int32_t act_w3_buf[INLINE_ACT_CAP] = {};
    double act_tau_buf[INLINE_ACT_CAP] = {};

    int32_t* act_r = act_r_buf;
    int32_t* act_p = act_p_buf;
    int32_t* act_lo1 = act_lo1_buf;
    int32_t* act_w1 = act_w1_buf;
    int32_t* act_lo2 = act_lo2_buf;
    int32_t* act_w2 = act_w2_buf;
    int32_t* act_lo3 = act_lo3_buf;
    int32_t* act_w3 = act_w3_buf;
    double* act_tau = act_tau_buf;

    std::vector<int32_t> act_r_heap, act_p_heap, act_lo1_heap, act_w1_heap;
    std::vector<int32_t> act_lo2_heap, act_w2_heap, act_lo3_heap, act_w3_heap;
    std::vector<double> act_tau_heap;

    // Lazy exact low-diversity tracker for the DIVERSE_WINDOW suffix (dormant unless diverse() returns false)
    bool low_div_valid = false;
    int low_div_cnt = 0;
    int64_t low_div_val[DIVERSE_MIN] = {};
    int32_t low_div_freq[DIVERSE_MIN] = {};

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
    int32_t detected_r = 0x7fffffff;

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

    BC_LoopDetector(const BC_LoopDetector&) = delete;
    BC_LoopDetector& operator=(const BC_LoopDetector&) = delete;
    BC_LoopDetector(BC_LoopDetector&& other) noexcept;
    BC_LoopDetector& operator=(BC_LoopDetector&& other) noexcept;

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
    struct DiverseCache
    {
        int32_t true_min_n = 0x7fffffff;
        int32_t scanned = 0;
        int count = 0;
        int64_t seen[DIVERSE_MIN];
    };

    void ensure_act_cap(int need);
    void rebind_act_inline();
    void ensure_tables();
    void grow_table(int32_t cur_t);
    void build_bloom();
    bool in_prompt(uint64_t kh);
    void update_low_div(int64_t evicted, int64_t token);
    bool diverse_cached(DiverseCache& dc, int32_t cur_t, int32_t p);
    bool is_loop(Run& run, int32_t cur_t, DiverseCache& dc);
    inline void set_run_bounds(Run& run, int32_t p)
    {
        int32_t tl = static_cast<int32_t>(p * tol);
        int32_t w = 2 * tl;
        run.tau = static_cast<double>(std::max<int32_t>(32, p));
        run.lo1 = p - tl; run.w1 = w;
        run.lo2 = 2 * (p - tl); run.w2 = 2 * w;
        run.lo3 = 3 * (p - tl); run.w3 = 3 * w;
    }
    inline void set_act_slot(int sl, int r, int32_t p)
    {
        int32_t tl = static_cast<int32_t>(p * tol);
        int32_t w = 2 * tl;
        act_r[sl] = r;
        act_p[sl] = p;
        act_tau[sl] = static_cast<double>(std::max<int32_t>(32, p));
        act_lo1[sl] = p - tl; act_w1[sl] = w;
        act_lo2[sl] = 2 * (p - tl); act_w2[sl] = 2 * w;
        act_lo3[sl] = 3 * (p - tl); act_w3[sl] = 3 * w;
    }
    inline void remove_act_slot(int sl)
    {
        int last = --active_runs;
        if (sl != last)
        {
            act_r[sl] = act_r[last];
            act_p[sl] = act_p[last];
            act_tau[sl] = act_tau[last];
            act_lo1[sl] = act_lo1[last]; act_w1[sl] = act_w1[last];
            act_lo2[sl] = act_lo2[last]; act_w2[sl] = act_w2[last];
            act_lo3[sl] = act_lo3[last]; act_w3[sl] = act_w3[last];
        }
        act_lo1[last] = 0x7fffffff; act_w1[last] = -1;
        act_lo2[last] = 0x7fffffff; act_w2[last] = -1;
        act_lo3[last] = 0x7fffffff; act_w3[last] = -1;
    }
    bool feed_slow_bucket4(
        Bucket4* b4_ptr, uint64_t kh, int32_t cur_t, int32_t h_slot, int32_t nh,
        const int32_t* dists, int ndists
    );
    bool feed_slow_generic(int e, uint64_t kh, int32_t cur_t, int32_t h_slot, int32_t nh);
};
