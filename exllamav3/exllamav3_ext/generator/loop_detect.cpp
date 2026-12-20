#include "loop_detect.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace
{

constexpr uint64_t M61 = BC_LoopDetector::LD_MOD;

inline uint64_t mulmod61(uint64_t a, uint64_t b)
{
    uint64_t lo, hi;
#if defined(_MSC_VER)
    lo = _umul128(a, b, &hi);
#else
    unsigned __int128 prod = static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    lo = static_cast<uint64_t>(prod);
    hi = static_cast<uint64_t>(prod >> 64);
#endif
    uint64_t lo_part = lo & M61;
    uint64_t hi_part = (hi << 3) | (lo >> 61);
    uint64_t s = lo_part + hi_part;
    if (s >= M61) s -= M61;
    return s;
}

inline uint64_t powmod61(uint64_t base, int exp)
{
    uint64_t r = 1;
    uint64_t b = base % M61;
    int e = exp;
    while (e > 0)
    {
        if (e & 1) r = mulmod61(r, b);
        b = mulmod61(b, b);
        e >>= 1;
    }
    return r;
}

inline uint64_t mod61_i64(int64_t v)
{
    if (v >= 0 && static_cast<uint64_t>(v) < M61)
        return static_cast<uint64_t>(v);
    int64_t m = static_cast<int64_t>(M61);
    int64_t r = v % m;
    if (r < 0) r += m;
    return static_cast<uint64_t>(r);
}

inline int bit_length_u64(uint64_t x)
{
    int bits = 0;
    while (x > 0)
    {
        x >>= 1;
        ++bits;
    }
    return bits;
}

}  // namespace

BC_LoopDetector::BC_LoopDetector
(
    int k_,
    int max_period_,
    int min_reps_,
    int min_len_,
    int exact_reps_,
    int exact_len_,
    double tol_,
    int gap_,
    int max_mult_,
    double min_frac_,
    double min_recent_,
    int lowdiv_len_,
    double prompt_frac_,
    int max_runs_,
    int ways_pos_
)
    : k(k_),
      max_period(max_period_),
      min_reps(min_reps_),
      min_len(min_len_),
      exact_reps(exact_reps_),
      exact_len(exact_len_),
      tol(tol_),
      gap(gap_),
      max_mult(max_mult_),
      min_frac(min_frac_),
      min_recent(min_recent_),
      lowdiv_len(lowdiv_len_),
      prompt_frac(prompt_frac_),
      max_runs(max_runs_),
      ways_pos(ways_pos_)
{
    bk = powmod61(LD_BASE, k);
    int s = 2;
    while (s < 2 * max_period)
        s <<= 1;
    max_slots = s;
    max_hashes = max_period * max_mult + 1;
    runs.resize(max_runs);
}

void BC_LoopDetector::reset()
{
    slots = 0;
    mask = 0;
    std::vector<uint64_t>().swap(key);
    std::vector<int32_t>().swap(newest);
    std::vector<int32_t>().swap(pos);
    std::vector<int8_t>().swap(head);
    std::vector<uint64_t>().swap(ring);
    std::vector<uint64_t>().swap(hashes);
    std::vector<int64_t>().swap(tokens);

    h = 0;
    t = -1;
    runs.assign(max_runs, Run{});
    active_runs = 0;

    bloom_built = false;
    has_pending_prompt = false;
    pending_tensor = at::Tensor();
    std::vector<int64_t>().swap(pending_vec);
    std::vector<uint8_t>().swap(bloom);
    bloom_mask = 0;

    detected_at = -1;
    period = -1;
}

size_t BC_LoopDetector::table_bytes() const
{
    return key.size() * sizeof(uint64_t)
         + newest.size() * sizeof(int32_t)
         + pos.size() * sizeof(int32_t)
         + head.size() * sizeof(int8_t)
         + hashes.size() * sizeof(uint64_t)
         + tokens.size() * sizeof(int64_t)
         + ring.size() * sizeof(uint64_t);
}

void BC_LoopDetector::ensure_tables()
{
    if (slots > 0)
        return;
    slots = std::min(512, max_slots);
    mask = static_cast<uint64_t>(slots - 1);
    key.assign(slots, 0);
    newest.assign(slots, -1);
    pos.assign(static_cast<size_t>(slots) * ways_pos, -1);
    head.assign(slots, 0);
    ring.assign(k, 0);
    hashes.assign(std::min(1024, max_hashes), 0);
    tokens.assign(DIVERSE_WINDOW, -1);
}

void BC_LoopDetector::grow_table(int32_t cur_t)
{
    int new_slots = std::min(slots * 2, max_slots);
    uint64_t new_mask = static_cast<uint64_t>(new_slots - 1);
    std::vector<uint64_t> new_key(new_slots, 0);
    std::vector<int32_t> new_newest(new_slots, -1);
    std::vector<int32_t> new_pos(static_cast<size_t>(new_slots) * ways_pos, -1);
    std::vector<int8_t> new_head(new_slots, 0);

    int32_t min_t = cur_t - max_period;
    int npos = ways_pos;
    for (int w = 0; w < slots; ++w)
    {
        uint64_t kh = key[w];
        if (kh == 0 || newest[w] < min_t)
            continue;
        int nb = static_cast<int>(kh & new_mask & ~1ULL);
        int dst = (new_newest[nb] <= new_newest[nb + 1]) ? nb : (nb + 1);
        new_key[dst] = kh;
        new_newest[dst] = newest[w];
        new_head[dst] = head[w];
        int32_t* src_p = pos.data() + static_cast<size_t>(w) * npos;
        int32_t* dst_p = new_pos.data() + static_cast<size_t>(dst) * npos;
        for (int j = 0; j < npos; ++j)
            dst_p[j] = src_p[j];
    }

    key.swap(new_key);
    newest.swap(new_newest);
    pos.swap(new_pos);
    head.swap(new_head);
    slots = new_slots;
    mask = new_mask;
}

void BC_LoopDetector::prime_tensor(const at::Tensor& prompt_ids)
{
    at::Tensor cpu_t = prompt_ids.is_cuda() ? prompt_ids.cpu() : prompt_ids;
    pending_tensor = cpu_t.contiguous();
    std::vector<int64_t>().swap(pending_vec);
    std::vector<uint8_t>().swap(bloom);
    bloom_mask = 0;
    bloom_built = false;
    has_pending_prompt = true;
}

void BC_LoopDetector::prime_list(std::vector<int64_t> prompt_ids)
{
    pending_vec = std::move(prompt_ids);
    pending_tensor = at::Tensor();
    std::vector<uint8_t>().swap(bloom);
    bloom_mask = 0;
    bloom_built = false;
    has_pending_prompt = true;
}

void BC_LoopDetector::build_bloom()
{
    if (bloom_built)
        return;

    const int64_t* ptr64 = nullptr;
    const int32_t* ptr32 = nullptr;
    int64_t len = 0;

    at::Tensor tmp_long;
    if (pending_tensor.defined())
    {
        len = pending_tensor.numel();
        if (pending_tensor.scalar_type() == at::kLong)
            ptr64 = pending_tensor.data_ptr<int64_t>();
        else if (pending_tensor.scalar_type() == at::kInt)
            ptr32 = pending_tensor.data_ptr<int32_t>();
        else
        {
            tmp_long = pending_tensor.to(at::kLong).contiguous();
            ptr64 = tmp_long.data_ptr<int64_t>();
        }
    }
    else
    {
        len = static_cast<int64_t>(pending_vec.size());
        ptr64 = pending_vec.data();
    }

    uint64_t eff_len = static_cast<uint64_t>(std::max<int64_t>(len, 1));
    int shift = std::max(10, bit_length_u64(eff_len * PROMPT_BLOOM_BITS - 1));
    size_t n = static_cast<size_t>(1ULL << shift);
    bloom_mask = static_cast<uint64_t>(n - 1);
    bloom.assign(n >> 3, 0);

    std::vector<uint64_t> pring(k, 0);
    uint64_t ph = 0;
    uint8_t* bdata = bloom.data();
    uint64_t bmask = bloom_mask;

    for (int64_t idx = 0; idx < len; ++idx)
    {
        int64_t tok = ptr64 ? ptr64[idx] : static_cast<int64_t>(ptr32[idx]);
        uint64_t tok1 = mod61_i64(tok + 1);
        int i = static_cast<int>(idx % k);
        uint64_t out = pring[i];
        pring[i] = tok1;
        uint64_t hb = mulmod61(ph, LD_BASE);
        if (idx >= k)
        {
            uint64_t ob = mulmod61(out, bk);
            hb = (hb >= ob) ? (hb - ob) : (hb + M61 - ob);
        }
        hb += tok1;
        if (hb >= M61) hb -= M61;
        ph = hb;
        if (idx >= k - 1)
        {
            uint64_t kh = ph ? ph : 1ULL;
            uint64_t b0 = kh & bmask;
            uint64_t b1 = (kh >> 21) & bmask;
            uint64_t b2 = (kh >> 42) & bmask;
            bdata[b0 >> 3] |= static_cast<uint8_t>(1u << (b0 & 7));
            bdata[b1 >> 3] |= static_cast<uint8_t>(1u << (b1 & 7));
            bdata[b2 >> 3] |= static_cast<uint8_t>(1u << (b2 & 7));
        }
    }

    pending_tensor = at::Tensor();
    std::vector<int64_t>().swap(pending_vec);
    has_pending_prompt = false;
    bloom_built = true;
}

bool BC_LoopDetector::in_prompt(uint64_t kh)
{
    if (!bloom_built)
    {
        if (!has_pending_prompt)
            return false;
        build_bloom();
    }
    const uint8_t* bdata = bloom.data();
    uint64_t b0 = kh & bloom_mask;
    if (!((bdata[b0 >> 3] >> (b0 & 7)) & 1u)) return false;
    uint64_t b1 = (kh >> 21) & bloom_mask;
    if (!((bdata[b1 >> 3] >> (b1 & 7)) & 1u)) return false;
    uint64_t b2 = (kh >> 42) & bloom_mask;
    if (!((bdata[b2 >> 3] >> (b2 & 7)) & 1u)) return false;
    return true;
}

bool BC_LoopDetector::diverse(int32_t cur_t, int32_t p) const
{
    int n = std::min(std::min(std::max<int>(p, 64), DIVERSE_WINDOW), static_cast<int>(cur_t) + 1);
    if (n < 32)
        return true;
    int64_t seen[DIVERSE_MIN] = {};
    int count = 0;
    const int64_t* tdata = tokens.data();
    for (int j = 0; j < n; ++j)
    {
        int idx = (cur_t - j) & (DIVERSE_WINDOW - 1);
        int64_t v = tdata[idx];
        bool dup = false;
        for (int s = 0; s < count; ++s)
        {
            if (seen[s] == v)
            {
                dup = true;
                break;
            }
        }
        if (!dup)
        {
            seen[count++] = v;
            if (count >= DIVERSE_MIN)
                return true;
        }
    }
    return false;
}

bool BC_LoopDetector::is_loop(Run& run, int32_t cur_t) const
{
    int32_t p = run.p;
    int32_t span = cur_t - run.start;
    double recent = run.recent;

    if (run.sourced >= PROMPT_SOURCED_MIN && run.sourced >= prompt_frac * run.unmatched)
        run.exempt = true;
    if (run.exempt && cur_t - run.sourced_last <= 2 * p)
        return false;

    bool exact = recent >= EXACT_RATE;
    int reps = exact ? exact_reps : min_reps;
    int length = exact ? exact_len : min_len;
    if (span < static_cast<int64_t>(reps) * p || span < length)
        return false;
    int32_t denom = std::max<int32_t>(span - p, 1);
    if (run.matched < min_frac * denom || recent < min_recent)
        return false;

    if (!diverse(cur_t, p))
        return exact || (recent >= NEAR_EXACT_RATE && span >= lowdiv_len);
    return true;
}

bool BC_LoopDetector::feed(int64_t token)
{
    ensure_tables();
    ++t;
    int32_t cur_t = t;

    // Rolling hash of the k-gram ending at cur_t
    uint64_t tok1 = mod61_i64(token + 1);
    int i = cur_t % k;
    uint64_t out = ring[i];
    ring[i] = tok1;
    uint64_t hb = mulmod61(h, LD_BASE);
    if (cur_t >= k)
    {
        uint64_t ob = mulmod61(out, bk);
        hb = (hb >= ob) ? (hb - ob) : (hb + M61 - ob);
    }
    hb += tok1;
    if (hb >= M61) hb -= M61;
    h = hb;

    tokens[cur_t & (DIVERSE_WINDOW - 1)] = token;
    if (cur_t < k - 1)
        return detected_at >= 0;

    // Grow k-gram table and hashes ring on demand
    if (slots < max_slots && cur_t >= (slots >> 1))
        grow_table(cur_t);
    if (static_cast<int>(hashes.size()) < max_hashes && cur_t >= static_cast<int>(hashes.size()))
        hashes.resize(std::min<size_t>(hashes.size() * 2, static_cast<size_t>(max_hashes)), 0);

    uint64_t kh = h ? h : 1ULL;

    // Earlier occurrences of this k-gram within max_period, as distances
    int b = static_cast<int>(kh & mask & ~1ULL);
    int e = -1;
    int32_t min_t = cur_t - max_period;
    if (key[b] == kh && newest[b] >= min_t)
        e = b;
    else if (key[b + 1] == kh && newest[b + 1] >= min_t)
        e = b + 1;

    int npos = ways_pos;
    int32_t dists_stack[16];
    std::vector<int32_t> dists_heap;
    int32_t* dists = dists_stack;
    int ndists = 0;
    if (npos > 16)
    {
        dists_heap.resize(npos);
        dists = dists_heap.data();
    }

    if (e >= 0)
    {
        const int32_t* pbase = pos.data() + static_cast<size_t>(e) * npos;
        for (int j = 0; j < npos; ++j)
        {
            int32_t x = pbase[j];
            if (x >= 0 && cur_t - x <= max_period)
                dists[ndists++] = cur_t - x;
        }
    }
    else
    {
        e = (newest[b] <= newest[b + 1]) ? b : (b + 1);
        key[e] = kh;
        int32_t* pbase = pos.data() + static_cast<size_t>(e) * npos;
        for (int j = 0; j < npos; ++j)
            pbase[j] = -1;
        head[e] = 0;
    }

    int nh = static_cast<int>(hashes.size());
    const uint64_t* hdata = hashes.data();

    // Update active runs (only check prompt Bloom filter lazily if an active run hits an unmatched token)
    if (active_runs > 0)
    {
        int8_t new_prompt_content = -1;  // -1: unevaluated, 0: false, 1: true
        for (int r = 0; r < max_runs; ++r)
        {
            Run& run = runs[r];
            if (!run.on)
                continue;
            int32_t p = run.p;
            int32_t tl = static_cast<int32_t>(p * tol);

            int hit_m = 0;
            int32_t hit_q = 0;
            if (ndists > 0)
            {
                for (int m = 1; m <= max_mult; ++m)
                {
                    int32_t lo = m * (p - tl);
                    int32_t hi = m * (p + tl);
                    for (int di = 0; di < ndists; ++di)
                    {
                        int32_t q = dists[di];
                        if (lo <= q && q <= hi)
                        {
                            hit_m = m;
                            hit_q = q;
                            break;
                        }
                    }
                    if (hit_m)
                        break;
                }
            }

            if (!hit_m)
            {
                for (int m = 1; m <= max_mult; ++m)
                {
                    int32_t s = cur_t - m * p;
                    if (s >= 0 && cur_t - s < nh && hdata[s % nh] == kh)
                    {
                        hit_m = m;
                        hit_q = m * p;
                        break;
                    }
                }
            }

            double tau = static_cast<double>(std::max<int32_t>(32, p));
            if (hit_m)
            {
                if (hit_m == 1 && hit_q != p)
                    run.p = hit_q;
                run.last = cur_t;
                run.matched += 1;
                run.recent += (1.0 - run.recent) / tau;
            }
            else if (cur_t - run.last > gap)
            {
                run.on = false;
                --active_runs;
                continue;
            }
            else
            {
                run.recent -= run.recent / tau;
                run.unmatched += 1;
                if (ndists == 0)
                {
                    if (new_prompt_content < 0)
                        new_prompt_content = in_prompt(kh) ? 1 : 0;
                    if (new_prompt_content)
                    {
                        run.sourced += 1;
                        run.sourced_last = cur_t;
                    }
                }
            }

            if (detected_at < 0 && is_loop(run, cur_t))
            {
                detected_at = cur_t;
                period = run.p;
            }
        }
    }

    // Start runs for distances no live run explains
    for (int di = 0; di < ndists; ++di)
    {
        int32_t q = dists[di];
        bool explained = false;
        if (active_runs > 0)
        {
            for (int r = 0; r < max_runs; ++r)
            {
                const Run& run = runs[r];
                if (!run.on)
                    continue;
                int32_t p = run.p;
                int32_t tl = static_cast<int32_t>(p * tol);
                for (int m = 1; m <= max_mult; ++m)
                {
                    if (std::abs(q - m * p) <= m * tl)
                    {
                        explained = true;
                        break;
                    }
                }
                if (explained)
                    break;
            }
        }
        if (explained)
            continue;

        int free_r = -1;
        for (int r = 0; r < max_runs; ++r)
        {
            if (!runs[r].on)
            {
                free_r = r;
                break;
            }
        }
        if (free_r < 0)
        {
            int best_r = 0;
            for (int r = 1; r < max_runs; ++r)
            {
                if (runs[r].matched < runs[best_r].matched)
                    best_r = r;
            }
            if (runs[best_r].matched > 1)
                continue;
            free_r = best_r;
        }
        else
        {
            ++active_runs;
        }

        Run& nr = runs[free_r];
        nr.on = true;
        nr.start = cur_t - q;
        nr.p = q;
        nr.last = cur_t;
        nr.matched = 1;
        nr.unmatched = 0;
        nr.sourced = 0;
        nr.sourced_last = 0;
        nr.exempt = false;
        nr.recent = 1.0;
    }

    // Record this k-gram
    hashes[cur_t % nh] = kh;
    int j = head[e];
    pos[static_cast<size_t>(e) * npos + j] = cur_t;
    head[e] = static_cast<int8_t>((j + 1) % npos);
    newest[e] = cur_t;
    return detected_at >= 0;
}

std::optional<int32_t> BC_LoopDetector::feed_many_tensor(const at::Tensor& token_ids)
{
    int32_t was = detected_at;
    at::Tensor cpu_t = token_ids.is_cuda() ? token_ids.cpu() : token_ids;
    cpu_t = cpu_t.contiguous();
    int64_t len = cpu_t.numel();
    if (cpu_t.scalar_type() == at::kLong)
    {
        const int64_t* ptr = cpu_t.data_ptr<int64_t>();
        for (int64_t idx = 0; idx < len; ++idx)
            if (feed(ptr[idx]))
                break;
    }
    else if (cpu_t.scalar_type() == at::kInt)
    {
        const int32_t* ptr = cpu_t.data_ptr<int32_t>();
        for (int64_t idx = 0; idx < len; ++idx)
            if (feed(static_cast<int64_t>(ptr[idx])))
                break;
    }
    else
    {
        at::Tensor long_t = cpu_t.to(at::kLong).contiguous();
        const int64_t* ptr = long_t.data_ptr<int64_t>();
        for (int64_t idx = 0; idx < len; ++idx)
            if (feed(ptr[idx]))
                break;
    }
    if (detected_at < 0)
        return std::nullopt;
    return (was < 0) ? detected_at : was;
}

std::optional<int32_t> BC_LoopDetector::feed_many_list(const std::vector<int64_t>& token_ids)
{
    int32_t was = detected_at;
    for (int64_t tok : token_ids)
        if (feed(tok))
            break;
    if (detected_at < 0)
        return std::nullopt;
    return (was < 0) ? detected_at : was;
}
