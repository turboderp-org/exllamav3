#include "loop_detect.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define LD_NOINLINE __attribute__((noinline))
#define LD_LIKELY(x) __builtin_expect(!!(x), 1)
#define LD_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define LD_NOINLINE
#define LD_LIKELY(x) (x)
#define LD_UNLIKELY(x) (x)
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
    if (LD_LIKELY(v >= 0 && static_cast<uint64_t>(v) < M61))
        return static_cast<uint64_t>(v);
    int64_t m = static_cast<int64_t>(M61);
    int64_t r = v % m;
    if (r < 0) r += m;
    return static_cast<uint64_t>(r);
}

inline int bit_length_u64(uint64_t x)
{
    if (x == 0) return 0;
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanReverse64(&idx, x);
    return static_cast<int>(idx) + 1;
#else
    return 64 - __builtin_clzll(x);
#endif
}

inline int32_t ring_index_sub(int32_t h_slot, int32_t age, int32_t nh)
{
    int32_t s = h_slot - age;
    return (s < 0) ? (s + nh) : s;
}

inline bool in_range_u32(int32_t q, int32_t lo, int32_t w)
{
    return static_cast<uint32_t>(q - lo) <= static_cast<uint32_t>(w);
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
    while (s < 2 * max_period) s <<= 1;
    max_slots = s;
    max_hashes = max_period * max_mult + 1;
    use_bucket4 = (ways_pos == 4);
    runs.resize(max_runs);
    ensure_act_cap(max_runs + 8);
}

BC_LoopDetector::BC_LoopDetector(BC_LoopDetector&& other) noexcept
    : k(other.k),
      max_period(other.max_period),
      min_reps(other.min_reps),
      min_len(other.min_len),
      exact_reps(other.exact_reps),
      exact_len(other.exact_len),
      tol(other.tol),
      gap(other.gap),
      max_mult(other.max_mult),
      min_frac(other.min_frac),
      min_recent(other.min_recent),
      lowdiv_len(other.lowdiv_len),
      prompt_frac(other.prompt_frac),
      max_runs(other.max_runs),
      ways_pos(other.ways_pos),
      bk(other.bk),
      max_slots(other.max_slots),
      max_hashes(other.max_hashes),
      slots(other.slots),
      mask(other.mask),
      use_bucket4(other.use_bucket4),
      buckets4(std::move(other.buckets4)),
      key(std::move(other.key)),
      newest(std::move(other.newest)),
      pos(std::move(other.pos)),
      head(std::move(other.head)),
      ring(std::move(other.ring)),
      ring_pos(other.ring_pos),
      h(other.h),
      hashes(std::move(other.hashes)),
      h_write(other.h_write),
      tokens(std::move(other.tokens)),
      t(other.t),
      runs(std::move(other.runs)),
      active_runs(other.active_runs),
      act_cap(other.act_cap),
      act_r_heap(std::move(other.act_r_heap)),
      act_p_heap(std::move(other.act_p_heap)),
      act_lo1_heap(std::move(other.act_lo1_heap)),
      act_w1_heap(std::move(other.act_w1_heap)),
      act_lo2_heap(std::move(other.act_lo2_heap)),
      act_w2_heap(std::move(other.act_w2_heap)),
      act_lo3_heap(std::move(other.act_lo3_heap)),
      act_w3_heap(std::move(other.act_w3_heap)),
      act_tau_heap(std::move(other.act_tau_heap)),
      low_div_valid(other.low_div_valid),
      low_div_cnt(other.low_div_cnt),
      bloom_built(other.bloom_built),
      has_pending_prompt(other.has_pending_prompt),
      pending_tensor(std::move(other.pending_tensor)),
      pending_vec(std::move(other.pending_vec)),
      bloom(std::move(other.bloom)),
      bloom_mask(other.bloom_mask),
      detected_at(other.detected_at),
      period(other.period),
      detected_r(other.detected_r)
{
    for (int i = 0; i < low_div_cnt; ++i)
    {
        low_div_val[i] = other.low_div_val[i];
        low_div_freq[i] = other.low_div_freq[i];
    }
    if (act_r_heap.empty())
    {
        for (int i = 0; i < INLINE_ACT_CAP; ++i)
        {
            act_r_buf[i] = other.act_r_buf[i];
            act_p_buf[i] = other.act_p_buf[i];
            act_lo1_buf[i] = other.act_lo1_buf[i];
            act_w1_buf[i] = other.act_w1_buf[i];
            act_lo2_buf[i] = other.act_lo2_buf[i];
            act_w2_buf[i] = other.act_w2_buf[i];
            act_lo3_buf[i] = other.act_lo3_buf[i];
            act_w3_buf[i] = other.act_w3_buf[i];
            act_tau_buf[i] = other.act_tau_buf[i];
        }
        rebind_act_inline();
    }
    else
    {
        act_r = act_r_heap.data();
        act_p = act_p_heap.data();
        act_lo1 = act_lo1_heap.data();
        act_w1 = act_w1_heap.data();
        act_lo2 = act_lo2_heap.data();
        act_w2 = act_w2_heap.data();
        act_lo3 = act_lo3_heap.data();
        act_w3 = act_w3_heap.data();
        act_tau = act_tau_heap.data();
    }
}

BC_LoopDetector& BC_LoopDetector::operator=(BC_LoopDetector&& other) noexcept
{
    if (this == &other) return *this;
    k = other.k; max_period = other.max_period; min_reps = other.min_reps; min_len = other.min_len;
    exact_reps = other.exact_reps; exact_len = other.exact_len; tol = other.tol; gap = other.gap;
    max_mult = other.max_mult; min_frac = other.min_frac; min_recent = other.min_recent;
    lowdiv_len = other.lowdiv_len; prompt_frac = other.prompt_frac;
    max_runs = other.max_runs; ways_pos = other.ways_pos;
    bk = other.bk; max_slots = other.max_slots; max_hashes = other.max_hashes;
    slots = other.slots; mask = other.mask; use_bucket4 = other.use_bucket4;
    buckets4 = std::move(other.buckets4);
    key = std::move(other.key); newest = std::move(other.newest);
    pos = std::move(other.pos); head = std::move(other.head);
    ring = std::move(other.ring); ring_pos = other.ring_pos; h = other.h;
    hashes = std::move(other.hashes); h_write = other.h_write;
    tokens = std::move(other.tokens); t = other.t;
    runs = std::move(other.runs); active_runs = other.active_runs;
    act_cap = other.act_cap;
    act_r_heap = std::move(other.act_r_heap);
    act_p_heap = std::move(other.act_p_heap);
    act_lo1_heap = std::move(other.act_lo1_heap);
    act_w1_heap = std::move(other.act_w1_heap);
    act_lo2_heap = std::move(other.act_lo2_heap);
    act_w2_heap = std::move(other.act_w2_heap);
    act_lo3_heap = std::move(other.act_lo3_heap);
    act_w3_heap = std::move(other.act_w3_heap);
    act_tau_heap = std::move(other.act_tau_heap);
    if (act_r_heap.empty())
    {
        for (int i = 0; i < INLINE_ACT_CAP; ++i)
        {
            act_r_buf[i] = other.act_r_buf[i];
            act_p_buf[i] = other.act_p_buf[i];
            act_lo1_buf[i] = other.act_lo1_buf[i];
            act_w1_buf[i] = other.act_w1_buf[i];
            act_lo2_buf[i] = other.act_lo2_buf[i];
            act_w2_buf[i] = other.act_w2_buf[i];
            act_lo3_buf[i] = other.act_lo3_buf[i];
            act_w3_buf[i] = other.act_w3_buf[i];
            act_tau_buf[i] = other.act_tau_buf[i];
        }
        rebind_act_inline();
    }
    else
    {
        act_r = act_r_heap.data();
        act_p = act_p_heap.data();
        act_lo1 = act_lo1_heap.data();
        act_w1 = act_w1_heap.data();
        act_lo2 = act_lo2_heap.data();
        act_w2 = act_w2_heap.data();
        act_lo3 = act_lo3_heap.data();
        act_w3 = act_w3_heap.data();
        act_tau = act_tau_heap.data();
    }
    low_div_valid = other.low_div_valid;
    low_div_cnt = other.low_div_cnt;
    for (int i = 0; i < low_div_cnt; ++i)
    {
        low_div_val[i] = other.low_div_val[i];
        low_div_freq[i] = other.low_div_freq[i];
    }
    bloom_built = other.bloom_built;
    has_pending_prompt = other.has_pending_prompt;
    pending_tensor = std::move(other.pending_tensor);
    pending_vec = std::move(other.pending_vec);
    bloom = std::move(other.bloom);
    bloom_mask = other.bloom_mask;
    detected_at = other.detected_at;
    period = other.period;
    detected_r = other.detected_r;
    return *this;
}

void BC_LoopDetector::rebind_act_inline()
{
    if (act_r_heap.empty())
    {
        act_r = act_r_buf;
        act_p = act_p_buf;
        act_tau = act_tau_buf;
        act_lo1 = act_lo1_buf; act_w1 = act_w1_buf;
        act_lo2 = act_lo2_buf; act_w2 = act_w2_buf;
        act_lo3 = act_lo3_buf; act_w3 = act_w3_buf;
    }
}

void BC_LoopDetector::ensure_act_cap(int need)
{
    if (need <= act_cap) return;
    int nc = std::max(need, act_cap * 2);
    act_r_heap.resize(nc, 0);
    act_p_heap.resize(nc, 0);
    act_lo1_heap.resize(nc, 0x7fffffff); act_w1_heap.resize(nc, -1);
    act_lo2_heap.resize(nc, 0x7fffffff); act_w2_heap.resize(nc, -1);
    act_lo3_heap.resize(nc, 0x7fffffff); act_w3_heap.resize(nc, -1);
    act_tau_heap.resize(nc, 32.0);
    if (act_r != act_r_buf)
    {
        for (int i = 0; i < active_runs; ++i)
        {
            act_r_heap[i] = act_r[i];
            act_p_heap[i] = act_p[i];
            act_tau_heap[i] = act_tau[i];
            act_lo1_heap[i] = act_lo1[i]; act_w1_heap[i] = act_w1[i];
            act_lo2_heap[i] = act_lo2[i]; act_w2_heap[i] = act_w2[i];
            act_lo3_heap[i] = act_lo3[i]; act_w3_heap[i] = act_w3[i];
        }
    }
    act_r = act_r_heap.data();
    act_p = act_p_heap.data();
    act_tau = act_tau_heap.data();
    act_lo1 = act_lo1_heap.data(); act_w1 = act_w1_heap.data();
    act_lo2 = act_lo2_heap.data(); act_w2 = act_w2_heap.data();
    act_lo3 = act_lo3_heap.data(); act_w3 = act_w3_heap.data();
    act_cap = nc;
}

void BC_LoopDetector::reset()
{
    slots = 0;
    mask = 0;
    std::vector<Bucket4>().swap(buckets4);
    std::vector<uint64_t>().swap(key);
    std::vector<int32_t>().swap(newest);
    std::vector<int32_t>().swap(pos);
    std::vector<int8_t>().swap(head);
    std::vector<uint64_t>().swap(ring);
    std::vector<uint64_t>().swap(hashes);
    std::vector<int64_t>().swap(tokens);

    ring_pos = 0;
    h = 0;
    h_write = 0;
    t = -1;
    runs.assign(max_runs, Run{});
    active_runs = 0;
    for (int i = 0; i < act_cap; ++i)
    {
        act_lo1[i] = 0x7fffffff; act_w1[i] = -1;
        act_lo2[i] = 0x7fffffff; act_w2[i] = -1;
        act_lo3[i] = 0x7fffffff; act_w3[i] = -1;
    }

    low_div_valid = false;
    low_div_cnt = 0;

    bloom_built = false;
    has_pending_prompt = false;
    pending_tensor = at::Tensor();
    std::vector<int64_t>().swap(pending_vec);
    std::vector<uint8_t>().swap(bloom);
    bloom_mask = 0;

    detected_at = -1;
    period = -1;
    detected_r = 0x7fffffff;
}

size_t BC_LoopDetector::table_bytes() const
{
    return buckets4.size() * sizeof(Bucket4)
         + key.size() * sizeof(uint64_t)
         + newest.size() * sizeof(int32_t)
         + pos.size() * sizeof(int32_t)
         + head.size() * sizeof(int8_t)
         + hashes.size() * sizeof(uint64_t)
         + tokens.size() * sizeof(int64_t)
         + ring.size() * sizeof(uint64_t);
}

void BC_LoopDetector::ensure_tables()
{
    if (LD_LIKELY(slots > 0)) return;
    slots = std::min(1024, max_slots);
    mask = static_cast<uint64_t>(slots - 1);
    if (use_bucket4)
    {
        buckets4.assign(slots, Bucket4{0, {0, 0, 0, 0}, 0});
    }
    else
    {
        key.assign(slots, 0);
        newest.assign(slots, -1);
        pos.assign(static_cast<size_t>(slots) * ways_pos, -1);
        head.assign(slots, 0);
    }
    ring.assign(k, 0);
    ring_pos = 0;
    hashes.assign(std::min(2048, max_hashes), 0);
    h_write = 0;
    tokens.assign(DIVERSE_WINDOW, -1);
}

void BC_LoopDetector::grow_table(int32_t cur_t)
{
    int new_slots = std::min(slots * 2, max_slots);
    uint64_t new_mask = static_cast<uint64_t>(new_slots - 1);
    int32_t min_t = cur_t - max_period;

    if (use_bucket4)
    {
        std::vector<Bucket4> nb(new_slots, Bucket4{0, {0, 0, 0, 0}, 0});
        const Bucket4* src_data = buckets4.data();
        Bucket4* dst_data = nb.data();
        for (int w = 0; w < slots; ++w)
        {
            const Bucket4& src = src_data[w];
            if (src.key == 0) continue;
            int32_t nw = static_cast<int32_t>(src.newest_head & 0x3fffffffu) - 1;
            if (nw < min_t) continue;
            size_t b = static_cast<size_t>(src.key & new_mask & ~1ULL);
            int32_t nw0 = static_cast<int32_t>(dst_data[b].newest_head & 0x3fffffffu) - 1;
            int32_t nw1 = static_cast<int32_t>(dst_data[b + 1].newest_head & 0x3fffffffu) - 1;
            dst_data[(nw0 <= nw1) ? b : (b + 1)] = src;
        }
        buckets4.swap(nb);
    }
    else
    {
        std::vector<uint64_t> new_key(new_slots, 0);
        std::vector<int32_t> new_newest(new_slots, -1);
        std::vector<int32_t> new_pos(static_cast<size_t>(new_slots) * ways_pos, -1);
        std::vector<int8_t> new_head(new_slots, 0);
        int npos = ways_pos;
        for (int w = 0; w < slots; ++w)
        {
            uint64_t kh = key[w];
            if (kh == 0 || newest[w] < min_t) continue;
            int nb = static_cast<int>(kh & new_mask & ~1ULL);
            int dst = (new_newest[nb] <= new_newest[nb + 1]) ? nb : (nb + 1);
            new_key[dst] = kh;
            new_newest[dst] = newest[w];
            new_head[dst] = head[w];
            const int32_t* src_p = pos.data() + static_cast<size_t>(w) * npos;
            int32_t* dst_p = new_pos.data() + static_cast<size_t>(dst) * npos;
            for (int j = 0; j < npos; ++j) dst_p[j] = src_p[j];
        }
        key.swap(new_key);
        newest.swap(new_newest);
        pos.swap(new_pos);
        head.swap(new_head);
    }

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
    if (bloom_built) return;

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

    uint64_t pring_stack[32];
    std::vector<uint64_t> pring_heap;
    uint64_t* pring = pring_stack;
    if (k > 32)
    {
        pring_heap.assign(k, 0);
        pring = pring_heap.data();
    }
    else
    {
        std::fill_n(pring_stack, k, 0);
    }
    int ri = 0;
    uint64_t ph = 0;
    uint8_t* bdata = bloom.data();
    uint64_t bmask = bloom_mask;
    const bool need_shift21 = bmask >= (1ULL << 21);
    const bool need_shift42 = bmask >= (1ULL << 42);

    for (int64_t idx = 0; idx < len; ++idx)
    {
        int64_t tok = ptr64 ? ptr64[idx] : static_cast<int64_t>(ptr32[idx]);
        uint64_t tok1 = mod61_i64(tok + 1);
        uint64_t out = pring[ri];
        pring[ri] = tok1;
        if (++ri == k) ri = 0;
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
            bdata[b0 >> 3] |= static_cast<uint8_t>(1u << (b0 & 7));
            if (need_shift21)
            {
                uint64_t b1 = (kh >> 21) & bmask;
                bdata[b1 >> 3] |= static_cast<uint8_t>(1u << (b1 & 7));
            }
            if (need_shift42)
            {
                uint64_t b2 = (kh >> 42) & bmask;
                bdata[b2 >> 3] |= static_cast<uint8_t>(1u << (b2 & 7));
            }
        }
    }

    pending_tensor = at::Tensor();
    std::vector<int64_t>().swap(pending_vec);
    has_pending_prompt = false;
    bloom_built = true;
}

bool BC_LoopDetector::in_prompt(uint64_t kh)
{
    if (LD_UNLIKELY(!bloom_built))
    {
        if (!has_pending_prompt) return false;
        build_bloom();
    }
    const uint8_t* bdata = bloom.data();
    uint64_t b0 = kh & bloom_mask;
    if (!((bdata[b0 >> 3] >> (b0 & 7)) & 1u)) return false;
    if (bloom_mask < (1ULL << 21)) return true;
    uint64_t b1 = (kh >> 21) & bloom_mask;
    if (!((bdata[b1 >> 3] >> (b1 & 7)) & 1u)) return false;
    if (bloom_mask < (1ULL << 42)) return true;
    uint64_t b2 = (kh >> 42) & bloom_mask;
    if (!((bdata[b2 >> 3] >> (b2 & 7)) & 1u)) return false;
    return true;
}

void BC_LoopDetector::update_low_div(int64_t evicted, int64_t token)
{
    int cnt = low_div_cnt;
    for (int i = 0; i < cnt; ++i)
    {
        if (low_div_val[i] == evicted)
        {
            if (--low_div_freq[i] == 0)
            {
                --cnt;
                low_div_val[i] = low_div_val[cnt];
                low_div_freq[i] = low_div_freq[cnt];
                low_div_cnt = cnt;
            }
            break;
        }
    }
    for (int i = 0; i < cnt; ++i)
    {
        if (low_div_val[i] == token)
        {
            ++low_div_freq[i];
            return;
        }
    }
    if (cnt < DIVERSE_MIN - 1)
    {
        low_div_val[cnt] = token;
        low_div_freq[cnt] = 1;
        low_div_cnt = cnt + 1;
    }
    else
    {
        low_div_valid = false;
        low_div_cnt = 0;
    }
}

bool BC_LoopDetector::diverse_cached(DiverseCache& dc, int32_t cur_t, int32_t p)
{
    if (low_div_valid)
        return false;
    int n = std::min(std::min(std::max<int>(p, 64), DIVERSE_WINDOW), static_cast<int>(cur_t) + 1);
    if (n < 32)
        return true;
    if (n >= dc.true_min_n)
        return true;

    int count = dc.count;
    int64_t* seen = dc.seen;
    const int64_t* tdata = tokens.data();
    for (int32_t j = dc.scanned; j < n; ++j)
    {
        int64_t v = tdata[(cur_t - j) & (DIVERSE_WINDOW - 1)];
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
            {
                dc.scanned = j + 1;
                dc.count = count;
                dc.true_min_n = j + 1;
                return true;
            }
        }
    }
    dc.scanned = n;
    dc.count = count;

    if (n == DIVERSE_WINDOW && count < DIVERSE_MIN && cur_t >= DIVERSE_WINDOW - 1)
    {
        low_div_cnt = count;
        for (int i = 0; i < count; ++i)
        {
            low_div_val[i] = seen[i];
            low_div_freq[i] = 0;
        }
        for (int j = 0; j < DIVERSE_WINDOW; ++j)
        {
            int64_t v = tdata[(cur_t - j) & (DIVERSE_WINDOW - 1)];
            for (int i = 0; i < count; ++i)
            {
                if (low_div_val[i] == v)
                {
                    ++low_div_freq[i];
                    break;
                }
            }
        }
        low_div_valid = true;
    }
    return false;
}

bool BC_LoopDetector::is_loop(Run& run, int32_t cur_t, DiverseCache& dc)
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

    if (!diverse_cached(dc, cur_t, p))
        return exact || (recent >= NEAR_EXACT_RATE && span >= lowdiv_len);
    return true;
}

LD_NOINLINE bool BC_LoopDetector::feed_slow_bucket4(
    Bucket4* b4_ptr, uint64_t kh, int32_t cur_t, int32_t h_slot, int32_t nh,
    const int32_t* dists_in, int ndists_in
)
{
    int32_t dists_buf[4];
    const int32_t* dptr = dists_in;
    int n_dists = ndists_in;
    if (!dptr)
    {
        dptr = dists_buf;
        n_dists = 0;
        if (b4_ptr->newest_head != 0)
        {
            for (int j = 0; j < 4; ++j)
            {
                int32_t x = b4_ptr->pos[j];
                if (x >= 0 && cur_t - x <= max_period)
                    dists_buf[n_dists++] = cur_t - x;
            }
        }
    }

    const uint64_t* hdata = hashes.data();
    Run* rarr = runs.data();
    uint16_t dist_explained_mask = 0;
    DiverseCache div_cache;

    if (active_runs > 0)
    {
        const int nact = active_runs;

        if (LD_LIKELY(nact <= 16))
        {
            uint8_t hit_m[16];
            int32_t hit_q[16];

            if (n_dists == 0)
            {
                int32_t s0[16], s1[16], s2[16];
                for (int sl = 0; sl < nact; ++sl)
                {
                    int32_t p = act_p[sl];
                    s0[sl] = (p < nh) ? ring_index_sub(h_slot, p, nh) : -1;
                    s1[sl] = (max_mult >= 2 && 2 * p < nh) ? ring_index_sub(h_slot, 2 * p, nh) : -1;
                    s2[sl] = (max_mult >= 3 && 3 * p < nh) ? ring_index_sub(h_slot, 3 * p, nh) : -1;
                }
                int8_t new_prompt_content = -1;
                const bool check_prompt = bloom_built || has_pending_prompt;
                for (int sl = nact - 1; sl >= 0; --sl)
                {
                    int r = act_r[sl];
                    Run& run = rarr[r];
                    int32_t p = act_p[sl];
                    int hm = 0;
                    int32_t hq = 0;
                    if (s0[sl] >= 0)
                    {
                        if (hdata[s0[sl]] == kh) { hm = 1; hq = p; }
                        else if (s1[sl] >= 0 && hdata[s1[sl]] == kh) { hm = 2; hq = 2 * p; }
                        else if (s2[sl] >= 0 && hdata[s2[sl]] == kh) { hm = 3; hq = 3 * p; }
                    }
                    double tau = act_tau[sl];
                    if (hm)
                    {
                        if (hm == 1 && hq != p)
                        {
                            run.p = hq;
                            set_run_bounds(run, hq);
                            set_act_slot(sl, r, hq);
                        }
                        run.last = cur_t;
                        run.matched += 1;
                        run.recent += (1.0 - run.recent) / tau;
                    }
                    else if (cur_t - run.last > gap)
                    {
                        run.on = false;
                        remove_act_slot(sl);
                        continue;
                    }
                    else
                    {
                        run.recent -= run.recent / tau;
                        run.unmatched += 1;
                        if (check_prompt)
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
                    if (detected_at < 0 && is_loop(run, cur_t, div_cache))
                    {
                        detected_at = cur_t;
                        period = run.p;
                        detected_r = r;
                    }
                    else if (detected_at == cur_t && r < detected_r && is_loop(run, cur_t, div_cache))
                    {
                        period = run.p;
                        detected_r = r;
                    }
                }
            }
            else
            {
                for (int sl = 0; sl < nact; ++sl) hit_m[sl] = 0;
                int alive = nact;
                const int32_t* lo1 = act_lo1; const int32_t* w1 = act_w1;
                for (int di = 0; di < n_dists; ++di)
                {
                    int32_t q = dptr[di];
                    bool hit_di = false;
                    for (int sl = 0; sl < nact; ++sl)
                    {
                        if (LD_UNLIKELY(in_range_u32(q, lo1[sl], w1[sl])))
                        {
                            if (!hit_m[sl]) { hit_m[sl] = 1; hit_q[sl] = q; --alive; hit_di = true; }
                        }
                    }
                    if (hit_di && di < 16) dist_explained_mask |= static_cast<uint16_t>(1u << di);
                }
                if (alive > 0 && max_mult >= 2)
                {
                    const int32_t* lo2 = act_lo2; const int32_t* w2 = act_w2;
                    for (int di = 0; di < n_dists; ++di)
                    {
                        int32_t q = dptr[di];
                        bool hit_di = false;
                        for (int sl = 0; sl < nact; ++sl)
                        {
                            if (LD_UNLIKELY(in_range_u32(q, lo2[sl], w2[sl])))
                            {
                                if (!hit_m[sl]) { hit_m[sl] = 2; hit_q[sl] = q; --alive; hit_di = true; }
                            }
                        }
                        if (hit_di && di < 16) dist_explained_mask |= static_cast<uint16_t>(1u << di);
                    }
                }
                if (alive > 0 && max_mult >= 3)
                {
                    const int32_t* lo3 = act_lo3; const int32_t* w3 = act_w3;
                    for (int di = 0; di < n_dists; ++di)
                    {
                        int32_t q = dptr[di];
                        bool hit_di = false;
                        for (int sl = 0; sl < nact; ++sl)
                        {
                            if (LD_UNLIKELY(in_range_u32(q, lo3[sl], w3[sl])))
                            {
                                if (!hit_m[sl]) { hit_m[sl] = 3; hit_q[sl] = q; --alive; hit_di = true; }
                            }
                        }
                        if (hit_di && di < 16) dist_explained_mask |= static_cast<uint16_t>(1u << di);
                    }
                }

                int32_t s0[16], s1[16], s2[16];
                for (int sl = 0; sl < nact; ++sl)
                {
                    if (hit_m[sl]) { s0[sl] = -1; continue; }
                    int32_t p = act_p[sl];
                    s0[sl] = (p < nh) ? ring_index_sub(h_slot, p, nh) : -1;
                    s1[sl] = (max_mult >= 2 && 2 * p < nh) ? ring_index_sub(h_slot, 2 * p, nh) : -1;
                    s2[sl] = (max_mult >= 3 && 3 * p < nh) ? ring_index_sub(h_slot, 3 * p, nh) : -1;
                }
                for (int sl = nact - 1; sl >= 0; --sl)
                {
                    int r = act_r[sl];
                    Run& run = rarr[r];
                    int32_t p = act_p[sl];
                    int hm = hit_m[sl];
                    int32_t hq = hit_q[sl];
                    if (!hm && s0[sl] >= 0)
                    {
                        if (hdata[s0[sl]] == kh) { hm = 1; hq = p; }
                        else if (s1[sl] >= 0 && hdata[s1[sl]] == kh) { hm = 2; hq = 2 * p; }
                        else if (s2[sl] >= 0 && hdata[s2[sl]] == kh) { hm = 3; hq = 3 * p; }
                    }
                    double tau = act_tau[sl];
                    if (hm)
                    {
                        if (hm == 1 && hq != p)
                        {
                            run.p = hq;
                            set_run_bounds(run, hq);
                            set_act_slot(sl, r, hq);
                        }
                        run.last = cur_t;
                        run.matched += 1;
                        run.recent += (1.0 - run.recent) / tau;
                    }
                    else if (cur_t - run.last > gap)
                    {
                        run.on = false;
                        remove_act_slot(sl);
                        continue;
                    }
                    else
                    {
                        run.recent -= run.recent / tau;
                        run.unmatched += 1;
                    }
                    if (detected_at < 0 && is_loop(run, cur_t, div_cache))
                    {
                        detected_at = cur_t;
                        period = run.p;
                        detected_r = r;
                    }
                    else if (detected_at == cur_t && r < detected_r && is_loop(run, cur_t, div_cache))
                    {
                        period = run.p;
                        detected_r = r;
                    }
                }
            }
        }
        else
        {
            std::vector<uint8_t> hit_m(nact, 0);
            std::vector<int32_t> hit_q(nact, 0);
            for (int mult = 1; mult <= max_mult; ++mult)
            {
                const int32_t* lo = (mult == 1) ? act_lo1 : ((mult == 2) ? act_lo2 : act_lo3);
                const int32_t* w  = (mult == 1) ? act_w1  : ((mult == 2) ? act_w2  : act_w3);
                for (int di = 0; di < n_dists; ++di)
                {
                    int32_t q = dptr[di];
                    bool any_di = false;
                    for (int sl = 0; sl < nact; ++sl)
                    {
                        if (!hit_m[sl] && in_range_u32(q, lo[sl], w[sl]))
                        {
                            hit_m[sl] = static_cast<uint8_t>(mult);
                            hit_q[sl] = q;
                            any_di = true;
                        }
                    }
                    if (any_di && di < 16) dist_explained_mask |= static_cast<uint16_t>(1u << di);
                }
            }
            int8_t new_prompt_content = -1;
            const bool check_prompt = (n_dists == 0) && (bloom_built || has_pending_prompt);
            for (int sl = nact - 1; sl >= 0; --sl)
            {
                int r = act_r[sl];
                Run& run = rarr[r];
                int32_t p = act_p[sl];
                int hm = hit_m[sl];
                int32_t hq = hit_q[sl];
                if (!hm)
                {
                    int32_t age = p;
                    if (age < nh && hdata[ring_index_sub(h_slot, age, nh)] == kh) { hm = 1; hq = age; }
                    else if (max_mult >= 2 && (age = 2 * p) < nh && hdata[ring_index_sub(h_slot, age, nh)] == kh) { hm = 2; hq = age; }
                    else if (max_mult >= 3 && (age = 3 * p) < nh && hdata[ring_index_sub(h_slot, age, nh)] == kh) { hm = 3; hq = age; }
                }
                double tau = act_tau[sl];
                if (hm)
                {
                    if (hm == 1 && hq != p)
                    {
                        run.p = hq;
                        set_run_bounds(run, hq);
                        set_act_slot(sl, r, hq);
                    }
                    run.last = cur_t;
                    run.matched += 1;
                    run.recent += (1.0 - run.recent) / tau;
                }
                else if (cur_t - run.last > gap)
                {
                    run.on = false;
                    remove_act_slot(sl);
                    continue;
                }
                else
                {
                    run.recent -= run.recent / tau;
                    run.unmatched += 1;
                    if (check_prompt)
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
                if (detected_at < 0 && is_loop(run, cur_t, div_cache))
                {
                    detected_at = cur_t;
                    period = run.p;
                    detected_r = r;
                }
                else if (detected_at == cur_t && r < detected_r && is_loop(run, cur_t, div_cache))
                {
                    period = run.p;
                    detected_r = r;
                }
            }
        }

        if (detected_at >= 0)
        {
            hashes[h_slot] = kh;
            uint32_t hd = b4_ptr->newest_head >> 30;
            b4_ptr->pos[hd] = cur_t;
            b4_ptr->newest_head = (((hd + 1u) & 3u) << 30) | static_cast<uint32_t>(cur_t + 1);
            return true;
        }
    }

    if (n_dists > 0 && (n_dists > 16 || dist_explained_mask != static_cast<uint16_t>((1u << n_dists) - 1u)))
    {
        for (int di = 0; di < n_dists; ++di)
        {
            if (di < 16 && (dist_explained_mask & (1u << di))) continue;
            int32_t q = dptr[di];
            bool explained = false;
            const int nact = active_runs;
            if (nact > 0)
            {
                const int32_t* lo1 = act_lo1; const int32_t* w1 = act_w1;
                const int32_t* lo2 = act_lo2; const int32_t* w2 = act_w2;
                const int32_t* lo3 = act_lo3; const int32_t* w3 = act_w3;
                for (int sl = 0; sl < nact; ++sl)
                {
                    bool h = in_range_u32(q, lo1[sl], w1[sl]);
                    if (max_mult >= 2) h = h || in_range_u32(q, lo2[sl], w2[sl]);
                    if (max_mult >= 3) h = h || in_range_u32(q, lo3[sl], w3[sl]);
                    if (h) { explained = true; break; }
                }
            }
            if (explained) continue;

            int free_r = -1;
            for (int r = 0; r < max_runs; ++r)
                if (!rarr[r].on) { free_r = r; break; }
            if (free_r < 0)
            {
                int best_r = 0;
                for (int r = 1; r < max_runs; ++r)
                    if (rarr[r].matched < rarr[best_r].matched) best_r = r;
                if (rarr[best_r].matched > 1) continue;
                free_r = best_r;
                for (int sl = 0; sl < active_runs; ++sl)
                    if (act_r[sl] == free_r) { set_act_slot(sl, free_r, q); break; }
            }
            else
            {
                ensure_act_cap(active_runs + 1);
                set_act_slot(active_runs++, free_r, q);
            }

            Run& nr = rarr[free_r];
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
            set_run_bounds(nr, q);
        }
    }

    hashes[h_slot] = kh;
    if (b4_ptr->newest_head == 0)
    {
        b4_ptr->pos[0] = cur_t;
        b4_ptr->pos[1] = -1;
        b4_ptr->pos[2] = -1;
        b4_ptr->pos[3] = -1;
        b4_ptr->newest_head = (1u << 30) | static_cast<uint32_t>(cur_t + 1);
    }
    else
    {
        uint32_t hd = b4_ptr->newest_head >> 30;
        b4_ptr->pos[hd] = cur_t;
        b4_ptr->newest_head = (((hd + 1u) & 3u) << 30) | static_cast<uint32_t>(cur_t + 1);
    }
    return false;
}

LD_NOINLINE bool BC_LoopDetector::feed_slow_generic(
    int e, uint64_t kh, int32_t cur_t, int32_t h_slot, int32_t nh
)
{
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
    int32_t* pos_ptr = pos.data() + static_cast<size_t>(e) * npos;
    for (int j = 0; j < npos; ++j)
    {
        int32_t x = pos_ptr[j];
        if (x >= 0 && cur_t - x <= max_period)
            dists[ndists++] = cur_t - x;
    }

    const uint64_t* hdata = hashes.data();
    Run* rarr = runs.data();
    uint16_t dist_explained_mask = 0;
    DiverseCache div_cache;

    if (active_runs > 0)
    {
        const int nact = active_runs;
        std::vector<uint8_t> hit_m(nact, 0);
        std::vector<int32_t> hit_q(nact, 0);
        for (int mult = 1; mult <= max_mult; ++mult)
        {
            const int32_t* lo = (mult == 1) ? act_lo1 : ((mult == 2) ? act_lo2 : act_lo3);
            const int32_t* w  = (mult == 1) ? act_w1  : ((mult == 2) ? act_w2  : act_w3);
            for (int di = 0; di < ndists; ++di)
            {
                int32_t q = dists[di];
                bool any_di = false;
                for (int sl = 0; sl < nact; ++sl)
                {
                    if (!hit_m[sl] && in_range_u32(q, lo[sl], w[sl]))
                    {
                        hit_m[sl] = static_cast<uint8_t>(mult);
                        hit_q[sl] = q;
                        any_di = true;
                    }
                }
                if (any_di && di < 16) dist_explained_mask |= static_cast<uint16_t>(1u << di);
            }
        }
        int8_t new_prompt_content = -1;
        const bool check_prompt = (ndists == 0) && (bloom_built || has_pending_prompt);
        for (int sl = nact - 1; sl >= 0; --sl)
        {
            int r = act_r[sl];
            Run& run = rarr[r];
            int32_t p = act_p[sl];
            int hm = hit_m[sl];
            int32_t hq = hit_q[sl];
            if (!hm)
            {
                int32_t age = p;
                if (age < nh && hdata[ring_index_sub(h_slot, age, nh)] == kh) { hm = 1; hq = age; }
                else if (max_mult >= 2 && (age = 2 * p) < nh && hdata[ring_index_sub(h_slot, age, nh)] == kh) { hm = 2; hq = age; }
                else if (max_mult >= 3 && (age = 3 * p) < nh && hdata[ring_index_sub(h_slot, age, nh)] == kh) { hm = 3; hq = age; }
            }
            double tau = act_tau[sl];
            if (hm)
            {
                if (hm == 1 && hq != p)
                {
                    run.p = hq;
                    set_run_bounds(run, hq);
                    set_act_slot(sl, r, hq);
                }
                run.last = cur_t;
                run.matched += 1;
                run.recent += (1.0 - run.recent) / tau;
            }
            else if (cur_t - run.last > gap)
            {
                run.on = false;
                remove_act_slot(sl);
                continue;
            }
            else
            {
                run.recent -= run.recent / tau;
                run.unmatched += 1;
                if (check_prompt)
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
            if (detected_at < 0 && is_loop(run, cur_t, div_cache))
            {
                detected_at = cur_t;
                period = run.p;
                detected_r = r;
            }
            else if (detected_at == cur_t && r < detected_r && is_loop(run, cur_t, div_cache))
            {
                period = run.p;
                detected_r = r;
            }
        }
        if (detected_at >= 0)
        {
            hashes[h_slot] = kh;
            int j = head[e];
            pos_ptr[j] = cur_t;
            head[e] = static_cast<int8_t>((j + 1 == npos) ? 0 : (j + 1));
            newest[e] = cur_t;
            return true;
        }
    }

    if (ndists > 0)
    {
        for (int di = 0; di < ndists; ++di)
        {
            if (di < 16 && (dist_explained_mask & (1u << di))) continue;
            int32_t q = dists[di];
            bool explained = false;
            for (int sl = 0; sl < active_runs; ++sl)
            {
                if (in_range_u32(q, act_lo1[sl], act_w1[sl]) ||
                    (max_mult >= 2 && in_range_u32(q, act_lo2[sl], act_w2[sl])) ||
                    (max_mult >= 3 && in_range_u32(q, act_lo3[sl], act_w3[sl])))
                {
                    explained = true;
                    break;
                }
            }
            if (explained) continue;
            int free_r = -1;
            for (int r = 0; r < max_runs; ++r)
                if (!rarr[r].on) { free_r = r; break; }
            if (free_r < 0)
            {
                int best_r = 0;
                for (int r = 1; r < max_runs; ++r)
                    if (rarr[r].matched < rarr[best_r].matched) best_r = r;
                if (rarr[best_r].matched > 1) continue;
                free_r = best_r;
                for (int sl = 0; sl < active_runs; ++sl)
                    if (act_r[sl] == free_r) { set_act_slot(sl, free_r, q); break; }
            }
            else
            {
                ensure_act_cap(active_runs + 1);
                set_act_slot(active_runs++, free_r, q);
            }
            Run& nr = rarr[free_r];
            nr.on = true; nr.start = cur_t - q; nr.p = q; nr.last = cur_t;
            nr.matched = 1; nr.unmatched = 0; nr.sourced = 0; nr.sourced_last = 0;
            nr.exempt = false; nr.recent = 1.0;
            set_run_bounds(nr, q);
        }
    }

    hashes[h_slot] = kh;
    int j = head[e];
    pos_ptr[j] = cur_t;
    head[e] = static_cast<int8_t>((j + 1 == npos) ? 0 : (j + 1));
    newest[e] = cur_t;
    return false;
}

bool BC_LoopDetector::feed(int64_t token)
{
    if (LD_UNLIKELY(slots == 0))
        ensure_tables();
    ++t;
    if (LD_UNLIKELY(detected_at >= 0))
        return true;
    int32_t cur_t = t;

    // Rolling hash of the k-gram ending at cur_t (zero idiv via ring_pos)
    uint64_t tok1 = mod61_i64(token + 1);
    int i = ring_pos;
    uint64_t out = ring[i];
    ring[i] = tok1;
    if (++ring_pos == k) ring_pos = 0;
    uint64_t hb = mulmod61(h, LD_BASE);
    if (LD_LIKELY(cur_t >= k))
    {
        uint64_t ob = mulmod61(out, bk);
        hb = (hb >= ob) ? (hb - ob) : (hb + M61 - ob);
    }
    hb += tok1;
    if (LD_UNLIKELY(hb >= M61)) hb -= M61;
    h = hb;

    int64_t evicted = 0;
    if (LD_UNLIKELY(low_div_valid))
        evicted = tokens[cur_t & (DIVERSE_WINDOW - 1)];
    tokens[cur_t & (DIVERSE_WINDOW - 1)] = token;
    if (LD_UNLIKELY(low_div_valid))
    {
        if (cur_t < DIVERSE_WINDOW) low_div_valid = false;
        else update_low_div(evicted, token);
    }

    if (LD_UNLIKELY(cur_t < k - 1))
    {
        if (++h_write == static_cast<int>(hashes.size())) h_write = 0;
        return false;
    }

    if (LD_UNLIKELY(slots < max_slots && cur_t >= (slots >> 1)))
        grow_table(cur_t);
    int nh = static_cast<int>(hashes.size());
    if (LD_UNLIKELY(nh < max_hashes && cur_t >= nh))
    {
        int new_nh = static_cast<int>(std::min<size_t>(static_cast<size_t>(nh) * 2, static_cast<size_t>(max_hashes)));
        hashes.resize(new_nh, 0);
        nh = new_nh;
        h_write = cur_t % nh;
    }
    int32_t h_slot = h_write;
    if (++h_write == nh) h_write = 0;

    uint64_t kh = h ? h : 1ULL;

    if (LD_LIKELY(use_bucket4))
    {
        Bucket4* bdata = buckets4.data();
        size_t b = static_cast<size_t>(kh & mask & ~1ULL);
        int32_t min_t = cur_t - max_period;
        int32_t nw0 = static_cast<int32_t>(bdata[b].newest_head & 0x3fffffffu) - 1;
        int32_t nw1 = static_cast<int32_t>(bdata[b + 1].newest_head & 0x3fffffffu) - 1;

        if (LD_LIKELY(bdata[b].key != kh && bdata[b + 1].key != kh))
        {
            Bucket4* dst = &bdata[(nw0 <= nw1) ? b : (b + 1)];
            if (active_runs == 0)
            {
                dst->key = kh;
                dst->pos[0] = cur_t;
                dst->pos[1] = -1;
                dst->pos[2] = -1;
                dst->pos[3] = -1;
                dst->newest_head = (1u << 30) | static_cast<uint32_t>(cur_t + 1);
                hashes[h_slot] = kh;
                return false;
            }
            if (active_runs == 1)
            {
                int32_t p = act_p[0];
                const uint64_t* hdata = hashes.data();
                int hm = 0, hq = 0;
                int32_t age = p;
                if (age < nh && hdata[ring_index_sub(h_slot, age, nh)] == kh) { hm = 1; hq = age; }
                else if (max_mult >= 2 && (age = 2 * p) < nh && hdata[ring_index_sub(h_slot, age, nh)] == kh) { hm = 2; hq = age; }
                else if (max_mult >= 3 && (age = 3 * p) < nh && hdata[ring_index_sub(h_slot, age, nh)] == kh) { hm = 3; hq = age; }
                int r = act_r[0];
                Run& run = runs[r];
                double tau = act_tau[0];
                DiverseCache div_cache;
                if (hm)
                {
                    if (hm == 1 && hq != p)
                    {
                        run.p = hq;
                        set_run_bounds(run, hq);
                        set_act_slot(0, act_r[0], hq);
                    }
                    run.last = cur_t;
                    run.matched += 1;
                    run.recent += (1.0 - run.recent) / tau;
                    if (detected_at < 0 && is_loop(run, cur_t, div_cache))
                    {
                        detected_at = cur_t;
                        period = run.p;
                        detected_r = r;
                    }
                    else if (detected_at == cur_t && r < detected_r && is_loop(run, cur_t, div_cache))
                    {
                        period = run.p;
                        detected_r = r;
                    }
                }
                else if (cur_t - run.last > gap)
                {
                    run.on = false;
                    remove_act_slot(0);
                }
                else
                {
                    run.recent -= run.recent / tau;
                    run.unmatched += 1;
                    if (LD_UNLIKELY(bloom_built || has_pending_prompt))
                    {
                        if (in_prompt(kh))
                        {
                            run.sourced += 1;
                            run.sourced_last = cur_t;
                        }
                    }
                    if (detected_at < 0 && is_loop(run, cur_t, div_cache))
                    {
                        detected_at = cur_t;
                        period = run.p;
                        detected_r = r;
                    }
                    else if (detected_at == cur_t && r < detected_r && is_loop(run, cur_t, div_cache))
                    {
                        period = run.p;
                        detected_r = r;
                    }
                }
                hashes[h_slot] = kh;
                dst->key = kh;
                dst->pos[0] = cur_t;
                dst->pos[1] = -1;
                dst->pos[2] = -1;
                dst->pos[3] = -1;
                dst->newest_head = (1u << 30) | static_cast<uint32_t>(cur_t + 1);
                return detected_at >= 0;
            }
            dst->key = kh;
            dst->newest_head = 0;
            return feed_slow_bucket4(dst, kh, cur_t, h_slot, nh, nullptr, 0);
        }

        Bucket4* b4_ptr = nullptr;
        if (bdata[b].key == kh && nw0 >= min_t)
            b4_ptr = &bdata[b];
        else if (bdata[b + 1].key == kh && nw1 >= min_t)
            b4_ptr = &bdata[b + 1];
        else
        {
            b4_ptr = &bdata[(nw0 <= nw1) ? b : (b + 1)];
            b4_ptr->key = kh;
            b4_ptr->newest_head = 0;
            return feed_slow_bucket4(b4_ptr, kh, cur_t, h_slot, nh, nullptr, 0);
        }

        int32_t dists[4];
        int nd = 0;
        if (b4_ptr->newest_head != 0)
        {
            for (int j = 0; j < 4; ++j)
            {
                int32_t x = b4_ptr->pos[j];
                if (x >= 0 && cur_t - x <= max_period)
                    dists[nd++] = cur_t - x;
            }
        }
        return feed_slow_bucket4(b4_ptr, kh, cur_t, h_slot, nh, dists, nd);
    }

    // Generic ways_pos != 4 path
    int b = static_cast<int>(kh & mask & ~1ULL);
    int32_t min_t = cur_t - max_period;
    int e = -1;
    if (key[b] == kh && newest[b] >= min_t)
        e = b;
    else if (key[b + 1] == kh && newest[b + 1] >= min_t)
        e = b + 1;
    else
    {
        e = (newest[b] <= newest[b + 1]) ? b : (b + 1);
        key[e] = kh;
        int32_t* pos_ptr = pos.data() + static_cast<size_t>(e) * ways_pos;
        for (int j = 0; j < ways_pos; ++j) pos_ptr[j] = -1;
        head[e] = 0;
    }
    return feed_slow_generic(e, kh, cur_t, h_slot, nh);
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
            if (feed(ptr[idx])) break;
    }
    else if (cpu_t.scalar_type() == at::kInt)
    {
        const int32_t* ptr = cpu_t.data_ptr<int32_t>();
        for (int64_t idx = 0; idx < len; ++idx)
            if (feed(static_cast<int64_t>(ptr[idx]))) break;
    }
    else
    {
        at::Tensor long_t = cpu_t.to(at::kLong).contiguous();
        const int64_t* ptr = long_t.data_ptr<int64_t>();
        for (int64_t idx = 0; idx < len; ++idx)
            if (feed(ptr[idx])) break;
    }
    if (detected_at < 0) return std::nullopt;
    return (was < 0) ? detected_at : was;
}

std::optional<int32_t> BC_LoopDetector::feed_many_list(const std::vector<int64_t>& token_ids)
{
    int32_t was = detected_at;
    for (int64_t tok : token_ids)
        if (feed(tok)) break;
    if (detected_at < 0) return std::nullopt;
    return (was < 0) ? detected_at : was;
}
