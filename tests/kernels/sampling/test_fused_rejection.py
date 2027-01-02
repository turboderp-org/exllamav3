"""
Contracts and statistical losslessness of fused_rejection_verify (generator/sampling_fused.cu)
and the sampling mode of dflash2_selector_walk (dflash2.cu).
"""

import math
import numpy as np
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.generator.draft_confidence import DraftConfidenceCalibrator
from exllamav3.generator.sampler import (
    ComboSampler,
    CustomSampler,
    SS_RepP,
    SS_Sample,
    SS_Temperature,
)
from exllamav3.generator.sampler.custom import draft_sample_logits, draft_sample_topk

F_TOPK, F_TOPP, F_MINP = 1, 2, 4


def _exact_target_probs(
    logits_1d: np.ndarray,
    mode: int,
    inv_temp: float = 1.0,
    minp_log: float = 0.0,
    filters: int = 0,
    top_k: int = 0,
    top_p: float = 1.0,
    inv_temp_filter: float = 1.0,
) -> np.ndarray:
    """Reference exact target probability vector p matching SS_Fused's modes 1, 2, and 3."""
    x = logits_1d.astype(np.float64)
    finite = np.isfinite(x)
    if not finite.any():
        p = np.zeros_like(x)
        p[0] = 1.0
        return p
    m = x[finite].max()
    keep = finite.copy()
    bias = np.zeros_like(x)

    if mode == 2 or (mode == 3 and (filters & F_MINP)):
        keep &= x >= (m + minp_log)

    if mode == 3:
        idx = np.flatnonzero(keep)
        vals = x[idx]
        order = np.argsort(-vals, kind = "stable")
        idx = idx[order]
        vals = vals[order]
        if (filters & F_TOPK) and 0 < top_k < len(idx):
            cutoff = vals[top_k - 1]
            # Exact ties at cutoff are all kept
            cut = int(np.searchsorted(-vals, -cutoff, side = "right"))
            idx = idx[:cut]
            vals = vals[:cut]
        if (filters & F_TOPP) and top_p < 1.0 and len(idx) > 0:
            w = np.exp((vals - m) * inv_temp_filter)
            w /= w.sum()
            cum = np.cumsum(w)
            # First index where cum >= top_p (include crossing token)
            cross = int(np.searchsorted(cum, top_p, side = "left"))
            cross = min(cross, len(idx) - 1)
            cval = vals[cross]
            # Handle exact tie group crossing top_p
            lo = int(np.searchsorted(-vals, -cval, side = "left"))
            hi = int(np.searchsorted(-vals, -cval, side = "right"))
            n_tie = hi - lo
            k_in_tie = cross - lo + 1
            idx = idx[:hi]
            vals = vals[:hi]
            if k_in_tie < n_tie:
                bias[idx[lo:hi]] = math.log(k_in_tie / n_tie)
        new_keep = np.zeros_like(keep)
        new_keep[idx] = True
        keep = new_keep

    out = np.zeros_like(x)
    sel = np.flatnonzero(keep)
    logw = (x[sel] - m) * inv_temp + bias[sel]
    logw -= logw.max()
    w = np.exp(logw)
    out[sel] = w / w.sum()
    return out


def _run_rej(
    logits,
    draft_ids,
    draft_cands,
    draft_probs,
    *,
    mode: int,
    inv_temp: float = 1.0,
    minp_log: float = 0.0,
    filters: int = 0,
    top_k: int = 0,
    top_p: float = 1.0,
    inv_temp_filter: float = 1.0,
    seed: int = 0,
    size: int | None = None,
    mask = None,
    bits = None,
    ws = None,
    hist = None,
    ctrl = None,
    out = None,
):
    W, dim = logits.shape
    dev = logits.device
    if ws is None:
        ws = torch.empty(W * ext.FUSED_SAMPLER_MAX_BLOCKS * 3, dtype = torch.float, device = dev)
    if hist is None and mode == 3:
        hist = torch.empty(W * ext.FUSED_SAMPLER_HIST_STRIDE, dtype = torch.uint8, device = dev)
    if ctrl is None:
        ctrl = torch.empty(ext.FUSED_SAMPLER_REJ_CTRL_BYTES, dtype = torch.uint8, device = dev)
    if out is None:
        out = torch.empty(2, dtype = torch.long, device = dev)
    ext.fused_rejection_verify(
        logits, mask, bits, draft_ids, draft_cands, draft_probs, out, ws, ctrl,
        size or dim, inv_temp, minp_log, seed, mode, filters, top_k, top_p, inv_temp_filter, hist,
    )
    return out


@pytest.mark.parametrize(
    "name,mode,inv_temp,minp_log,filters,top_k,top_p,inv_temp_filter,dtype,mask_kind",
    [
        ("cat_t1_f16", 1, 1.0, 0.0, 0, 0, 1.0, 1.0, torch.half, None),
        ("cat_t07_f32", 1, 1.0 / 0.7, 0.0, 0, 0, 1.0, 1.0, torch.float, None),
        ("minp_tf_f16", 2, 1.0 / 0.8, 0.8 * math.log(0.1), 0, 0, 1.0, 1.0, torch.half, None),
        ("minp_tl_f32", 2, 1.0 / 1.2, math.log(0.08), 0, 0, 1.0, 1.0, torch.float, None),
        ("topk_f16", 3, 1.0, 0.0, F_TOPK, 10, 1.0, 1.0, torch.half, None),
        ("topp_ties_f32", 3, 1.0, 0.0, F_TOPP, 0, 0.75, 1.0, torch.float, None),
        ("combo_all_f16", 3, 1.0 / 0.85, math.log(0.05), F_MINP | F_TOPK | F_TOPP, 12, 0.85, 1.0, torch.half, None),
        ("mask_half", 2, 1.0, math.log(0.05), 0, 0, 1.0, 1.0, torch.half, "half"),
        ("mask_bits", 3, 1.0, 0.0, F_TOPP, 0, 0.8, 1.0, torch.half, "bits"),
    ],
)
@pytest.mark.parametrize("W", [1, 2])
def test_rejection_exact_marginal(
    device, name, mode, inv_temp, minp_log, filters, top_k, top_p, inv_temp_filter, dtype, mask_kind, W
):
    """Empirical marginal distribution and acceptance rate match exact target p across all modes,
    masks, dtypes, and both serial (W=1) and batched (W=2) paths."""
    rng = np.random.default_rng(1234 + W)
    V, K = 32, 8
    size = 28  # exercise size < dim
    raw = rng.normal(0.0, 1.2, size = (W, V)).astype(np.float32)
    if name == "topp_ties_f32":
        # Create an exact tie group in the middle of the top-P mass to exercise part_bias
        raw[0, 4:10] = raw[0, 4]
    logits = torch.tensor(raw, dtype = dtype, device = device)
    logits_orig = logits.clone()

    mask, bits = None, None
    eff_row0 = logits[0].float().cpu().numpy().copy()
    eff_row0[size:] = -np.inf
    if mask_kind == "half":
        m_np = np.zeros((1, V), dtype = np.float16)
        m_np[0, [0, 3, 7, 15]] = -np.inf
        mask = torch.tensor(m_np, dtype = torch.half, device = device)
        eff_row0[[0, 3, 7, 15]] = -np.inf
    elif mask_kind == "bits":
        words = (V + 31) // 32
        b_u32 = np.full((1, words), 0xFFFFFFFF, dtype = np.uint32)
        for t in (1, 2, 6, 11):
            b_u32[0, t >> 5] &= ~np.uint32(1 << (t & 31))
            eff_row0[t] = -np.inf
        bits = torch.tensor(b_u32.view(np.int32), dtype = torch.int32, device = device)

    p_ref = _exact_target_probs(eff_row0, mode, inv_temp, minp_log, filters, top_k, top_p, inv_temp_filter)

    # Shifted/noisy proposal q supported on K=8 candidates (intentionally overlapping some masked ids too)
    cands_np = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype = np.int64)
    q_logits = raw[0, cands_np] * 0.6 + rng.normal(0.0, 0.7, size = K)
    q_logits -= q_logits.max()
    q_probs_np = np.exp(q_logits)
    q_probs_np /= q_probs_np.sum()

    q_full = np.zeros(V, dtype = np.float64)
    q_full[cands_np] = q_probs_np
    expected_acc = float(np.minimum(p_ref, q_full).sum())

    cands_t = torch.tensor(cands_np, dtype = torch.long, device = device).unsqueeze(0)
    probs_t = torch.tensor(q_probs_np, dtype = torch.float, device = device).unsqueeze(0)
    ws = torch.empty(W * ext.FUSED_SAMPLER_MAX_BLOCKS * 3, dtype = torch.float, device = device)
    hist = torch.empty(W * ext.FUSED_SAMPLER_HIST_STRIDE, dtype = torch.uint8, device = device) if mode == 3 else None
    ctrl = torch.empty(ext.FUSED_SAMPLER_REJ_CTRL_BYTES, dtype = torch.uint8, device = device)
    out = torch.empty(2, dtype = torch.long, device = device)

    N = 12000
    sampled_drafts = rng.choice(cands_np, size = N, p = q_probs_np)
    draft_buf = torch.tensor(sampled_drafts, dtype = torch.long, device = device)
    out_all = torch.empty((N, 2), dtype = torch.long, device = device)

    for i in range(N):
        ext.fused_rejection_verify(
            logits, mask, bits, draft_buf[i:i + 1], cands_t, probs_t, out_all[i], ws, ctrl,
            size, inv_temp, minp_log, i + 17, mode, filters, top_k, top_p, inv_temp_filter, hist,
        )

    res = out_all.cpu().numpy()
    acc = (res[:, 0] == 1)
    emitted = np.where(acc, sampled_drafts, res[:, 1])

    # Input logits must never be mutated
    assert torch.equal(logits, logits_orig)
    # Zero probability tokens must never be emitted
    zero_mass = (p_ref == 0.0)
    assert np.bincount(emitted, minlength = V)[zero_mass].sum() == 0

    emp_p = np.bincount(emitted, minlength = V) / N
    emp_acc = float(acc.mean())

    # Total variation distance and acceptance rate within tight statistical tolerance (N=12000)
    tv = 0.5 * np.abs(emp_p - p_ref).sum()
    assert tv < 0.025, f"{name} W={W}: TV={tv:.4f} too large (max diff={np.abs(emp_p - p_ref).max():.4f})"
    assert abs(emp_acc - expected_acc) < 0.02, (
        f"{name} W={W}: acc={emp_acc:.4f} vs expected={expected_acc:.4f}"
    )


def test_rejection_batched_chain_and_edge_cases(device):
    """Multi-step W=4 chain acceptance distribution, exact p==q guard, duplicate candidates,
    out-of-range ids, and p_x==0 rejection."""
    V, K = 32, 4
    W, n_draft = 4, 3
    rng = np.random.default_rng(77)

    # 1. Exact p == q on row 0..2: must accept all 3 drafts 100% of the time and emit bonus from row 3
    logits = torch.tensor(rng.normal(0.0, 1.0, size = (W, V)), dtype = torch.float, device = device)
    # Put all mass on top-4 tokens via bitmask so top-4 q == exact p
    cands_np = np.array([2, 5, 11, 19], dtype = np.int64)
    b_u32 = np.zeros((1, 1), dtype = np.uint32)
    for t in cands_np:
        b_u32[0, 0] |= np.uint32(1 << t)
    bits = torch.tensor(b_u32.view(np.int32), dtype = torch.int32, device = device)
    probs_list = []
    for r in range(n_draft):
        sub = logits[r, cands_np].float()
        probs_list.append(torch.softmax(sub, dim = -1))
    probs_t = torch.stack(probs_list, dim = 0)
    cands_t = torch.tensor(cands_np, dtype = torch.long, device = device).unsqueeze(0).expand(n_draft, K).contiguous()
    draft_ids = torch.tensor([2, 11, 19], dtype = torch.long, device = device)

    for s in range(50):
        out = _run_rej(logits, draft_ids, cands_t, probs_t, mode = 1, bits = bits, seed = s)
        acc, bonus = out.tolist()
        assert acc == n_draft, f"expected full accept when p==q, got acc={acc}"
        assert bonus in cands_np

    # 2. Duplicate candidate IDs sum their q_c properly: if [5, 5, 2, 2] has q=[0.25, 0.25, 0.25, 0.25],
    #    q_5 = 0.50; when p_5 = 0.25, theoretical accept rate for draft_id=5 is 0.50 (NOT 1.0!)
    logits_dup = torch.full((2, V), -1e4, dtype = torch.float, device = device)
    logits_dup[0, 5] = 0.0
    logits_dup[0, 2] = math.log(3.0)  # p_5 = 0.25, p_2 = 0.75
    cands_dup = torch.tensor([[5, 5, 2, 2]], dtype = torch.long, device = device)
    probs_dup = torch.tensor([[0.25, 0.25, 0.25, 0.25]], dtype = torch.float, device = device)
    did_dup = torch.tensor([5], dtype = torch.long, device = device)
    ws = torch.empty(2 * ext.FUSED_SAMPLER_MAX_BLOCKS * 3, dtype = torch.float, device = device)
    ctrl = torch.empty(ext.FUSED_SAMPLER_REJ_CTRL_BYTES, dtype = torch.uint8, device = device)
    out = torch.empty(2, dtype = torch.long, device = device)
    accs = 0
    for s in range(1000):
        ext.fused_rejection_verify(
            logits_dup, None, None, did_dup, cands_dup, probs_dup, out, ws, ctrl,
            V, 1.0, 0.0, s + 1, 1, 0, 0, 1.0, 1.0, None,
        )
        a, tok = out.tolist()
        if a == 1:
            accs += 1
        else:
            assert tok == 2  # residual mass is 100% on token 2
    assert 0.42 < accs / 1000.0 < 0.58, f"duplicate cands accept rate {accs / 1000:.3f} != 0.50"

    # 3. Out-of-range draft_id (>= size) and out-of-range cands must always reject cleanly
    did_oor = torch.tensor([V + 5], dtype = torch.long, device = device)
    cands_oor = torch.tensor([[-1, V + 5, 2, 5]], dtype = torch.long, device = device)
    probs_oor = torch.tensor([[0.25, 0.25, 0.25, 0.25]], dtype = torch.float, device = device)
    out = _run_rej(logits_dup, did_oor, cands_oor, probs_oor, mode = 1, size = 16, seed = 42)
    assert out[0].item() == 0 and out[1].item() in (2, 5)


def test_custom_sampler_rejection_paths(device):
    """Both batched CustomSampler.verify_rejection and serial CustomSampler.forward(draft_verify=...)
    work cleanly, including non-fused prefix steps like SS_RepP."""
    V, K = 64, 16
    logits = torch.randn((1, 4, V), dtype = torch.half, device = device)
    sampler = ComboSampler(temperature = 0.8, min_p = 0.05, top_p = 0.95)
    spec = sampler.draft_sample_spec()
    assert spec is not None and spec[0] > 0.0 and spec[1] < 0.0

    ds = {
        "inv_temp": torch.tensor([spec[0]], dtype = torch.float, device = device),
        "minp_log": torch.tensor([spec[1]], dtype = torch.float, device = device),
        "seed": 99,
    }
    ids, conf, cands, probs = draft_sample_logits(logits[:, :3, :], ds)
    assert ids.shape == (1, 3) and cands.shape == (1, 3, K) and probs.shape == (1, 3, K)
    torch.testing.assert_close(probs.sum(dim = -1), torch.ones((1, 3), device = device), atol = 1e-5, rtol = 0)

    out = sampler.verify_rejection(logits, ids[0], cands[0], probs[0], rand_u32 = 123)
    acc, tok = out.tolist()
    assert 0 <= acc <= 3 and 0 <= tok < V

    # Serial path with SS_RepP prefix step (not fused_only, but terminal step is SS_Fused)
    repp_sampler = CustomSampler([SS_RepP(1.15), SS_Temperature(0.8), SS_Sample()])
    assert not repp_sampler.fused_only and repp_sampler.draft_sample_spec() is not None
    past_ids = torch.tensor([[1, 2, 3, 4]], dtype = torch.long, device = device)
    tok_s = repp_sampler.forward(
        logits[:, 0:1, :],
        past_ids,
        rand_u32 = 456,
        draft_verify = (ids[0, 0:1], cands[0, 0:1], probs[0, 0:1]),
    )
    assert tok_s.shape == (1, 1) and 0 <= tok_s.item() < V

    # Top-n-sigma in both Mode 2 (alone / with min_p) and Mode 3 (with top_k/top_p)
    for kw, expect_minp in [
        (dict(temperature = 0.8, top_n_sigma = 1.2), False),
        (dict(temperature = 0.8, top_n_sigma = 1.2, min_p = 0.05), True),
        (dict(temperature = 0.8, top_n_sigma = 1.2, min_p = 0.05, top_k = 32, top_p = 0.9), True),
    ]:
        ns_sampler = ComboSampler(**kw)
        ns_spec = ns_sampler.draft_sample_spec()
        assert ns_spec is not None and ns_spec[0] > 0.0
        assert (ns_spec[1] < 0.0) == expect_minp
        out_ns = ns_sampler.verify_rejection(logits, ids[0], cands[0], probs[0], rand_u32 = 789)
        acc_ns, tok_ns = out_ns.tolist()
        assert 0 <= acc_ns <= 3 and 0 <= tok_ns < V


def test_dflash2_selector_walk_sampling(device):
    """dflash2_selector_walk sampling mode matches _walk_torch probabilities, preserves greedy rows
    in mixed batches, and writes un-noised scores to conf."""
    if not ext.HAS_DFLASH2:
        pytest.skip("dflash2 extension not available")
    torch.manual_seed(0)
    bsz, rows, k, r, vocab = 2, 5, 16, 32, 128
    unary = torch.randn((bsz, rows, k), dtype = torch.float, device = device)
    cands = torch.stack([
        torch.stack([torch.randperm(vocab, device = device)[:k] for _ in range(rows)])
        for _ in range(bsz)
    ])
    gate = torch.randn((bsz, rows, r), dtype = torch.half, device = device)
    pred_cb = torch.randn((vocab, r), dtype = torch.half, device = device)
    succ_cb = torch.randn((vocab, r), dtype = torch.half, device = device)
    anchor = torch.randint(0, vocab, (bsz,), dtype = torch.long, device = device)

    # Row 0: sampling with T=0.8 + min_p=0.1; Row 1: greedy (inv_temp = 0.0)
    inv_temp = torch.tensor([1.0 / 0.8, 0.0], dtype = torch.float, device = device)
    minp_log = torch.tensor([math.log(0.1), 0.0], dtype = torch.float, device = device)

    out_s = torch.empty((bsz, rows + 1), dtype = torch.long, device = device)
    conf_s = torch.empty((bsz, rows + 1), dtype = torch.float, device = device)
    probs_s = torch.empty((bsz, rows, k), dtype = torch.float, device = device)
    ext.dflash2_selector_walk(
        unary, cands, gate, pred_cb, succ_cb, anchor, out_s, conf_s,
        inv_temp = inv_temp, minp_log = minp_log, out_probs = probs_s, seed = 42,
    )

    # Compare row 1 against pure greedy walk: must be bit-identical, probs all zero
    out_g = torch.empty((bsz, rows + 1), dtype = torch.long, device = device)
    conf_g = torch.empty((bsz, rows + 1), dtype = torch.float, device = device)
    ext.dflash2_selector_walk(unary, cands, gate, pred_cb, succ_cb, anchor, out_g, conf_g)
    assert torch.equal(out_s[1], out_g[1])
    torch.testing.assert_close(conf_s[1], conf_g[1], atol = 1e-5, rtol = 0)
    assert (probs_s[1] == 0.0).all()

    # Verify row 0 probabilities and un-noised conf at every step against exact PyTorch recomputation
    for step in range(rows):
        prev_tok = out_s[0, step].item()
        a_emb = pred_cb[prev_tok].float()
        b_emb = succ_cb[cands[0, step]].float()
        scores = unary[0, step] + (b_emb * (a_emb * gate[0, step].float())).sum(dim = -1)
        m = scores.max()
        keep = scores >= m + minp_log[0]
        scaled = torch.where(keep, (scores - m) * inv_temp[0], torch.tensor(-float("inf"), device = device))
        expected_p = torch.softmax(scaled, dim = -1)
        torch.testing.assert_close(probs_s[0, step], expected_p, atol = 1e-5, rtol = 0)
        picked = out_s[0, step + 1].item()
        pick_idx = (cands[0, step] == picked).nonzero(as_tuple = False)[0, 0].item()
        assert expected_p[pick_idx].item() > 0.0
        torch.testing.assert_close(conf_s[0, step + 1], m, atol = 1e-4, rtol = 0)


@pytest.mark.parametrize("mode,filters", [(1, 0), (2, 0), (3, F_MINP | F_TOPK | F_TOPP)])
def test_rejection_large_vocab(device, mode, filters):
    """Multi-block (num_blocks=128) verification at real LLM vocab size (V=152064, K=16, W=5)."""
    V, W, K = 152064, 5, 16
    torch.manual_seed(7 + mode)
    logits = torch.randn((W, V), dtype = torch.half, device = device)
    # Plant a sharp peak in the upper half of the vocab to exercise cross-block max & bloom filter
    hot = torch.tensor([120001, 95432, 151999, 42, 77777, 130000, 12, 88888,
                        50000, 50001, 50002, 50003, 50004, 50005, 50006, 50007],
                       dtype = torch.long, device = device)
    for r in range(W):
        logits[r, hot] = torch.linspace(9.0, 5.0, K, dtype = torch.half, device = device)
    cands = hot.unsqueeze(0).expand(W - 1, K).contiguous()
    # Proposal matches target on hot tokens so acceptance should be high and residual must stay valid
    probs = torch.softmax(logits[:W - 1, hot].float(), dim = -1)
    draft_ids = hot[:W - 1].clone()
    out = _run_rej(
        logits, draft_ids, cands, probs,
        mode = mode, inv_temp = 1.0, minp_log = math.log(0.05),
        filters = filters, top_k = 32, top_p = 0.95, seed = 123,
    )
    acc, tok = out.tolist()
    assert 0 <= acc <= W - 1 and 0 <= tok < V


@pytest.mark.parametrize("kernel", ["walk", "topk", "cpu"])
def test_draft_cut_keeps_target_distribution(device, kernel):
    """Cutting a sampled block by its confidence scores (reach_cut) leaves the distribution of the emitted token as it is:
    whether a position is verified must not depend on the token drawn for it."""
    if kernel == "walk" and not ext.HAS_DFLASH2:
        pytest.skip("dflash2 extension not available")
    N, K, V = 12000, 4, 32
    torch.manual_seed(5)
    logits = torch.full((1, V), -float("inf"), device = device)
    logits[0, :K] = torch.tensor([2.6, 2.4, 1.5, 1.0])
    target = torch.softmax(logits[0], dim = -1)
    unary = torch.tensor([3.0, 2.2, 1.5, 0.5], device = device).expand(N, 1, K).contiguous()
    cands = torch.arange(K, device = device).expand(N, 1, K).contiguous()
    ones, zeros = torch.ones(N), torch.zeros(N)

    if kernel == "walk":
        flat = torch.zeros((V, 32), dtype = torch.half, device = device)
        ids, conf = torch.empty((N, 2), dtype = torch.long, device = device), torch.empty((N, 2), device = device)
        probs = torch.empty((N, 1, K), device = device)
        ext.dflash2_selector_walk(
            unary, cands, torch.zeros((N, 1, 32), dtype = torch.half, device = device), flat, flat,
            torch.zeros(N, dtype = torch.long, device = device), ids, conf,
            inv_temp = ones.to(device), minp_log = zeros.to(device), out_probs = probs, seed = 3,
        )
        ids, conf = ids[:, 1:], conf[:, 1:]
    else:
        dev = device if kernel == "topk" else "cpu"
        ids, conf, probs = draft_sample_topk(unary.to(dev), cands.to(dev), {"inv_temp": ones, "minp_log": zeros, "seed": 3})
        ids, probs = ids.to(device), probs.to(device)

    # Scores below 2 are seldom accepted, the others always
    cal = DraftConfidenceCalibrator(confidence = 0.25, burn_in = 0.0)
    for score in (0.5, 1.5, 2.5, 3.5):
        for _ in range(20): cal.add_label(score, score > 2.0)
    kept = [cal.reach_cut(row) == 1 for row in conf.tolist()]

    emitted = torch.multinomial(target, N, replacement = True)
    for i in (i for i in range(N) if kept[i]):
        n, token = _run_rej(logits, ids[i], cands[i], probs[i], mode = 1, seed = i + 17).unbind()
        emitted[i] = torch.where(n == 1, ids[i, 0], token)
    tv = 0.5 * (torch.bincount(emitted, minlength = V) / N - target).abs().sum().item()
    assert tv < 0.025, f"TV={tv:.4f}"


def test_draft_topk_sample_cuda_matches_cpu(device):
    """CUDA draft_topk_sample kernel matches CPU PyTorch reference probabilities, greedy fallback,
    un-noised conf, and winning index."""
    torch.manual_seed(11)
    bsz, rows, K, V = 3, 4, 16, 1000
    unary = torch.randn((bsz, rows, K), dtype = torch.float, device = device)
    cands = torch.randint(0, V, (bsz, rows, K), dtype = torch.long, device = device)
    # Row 0: T=0.8 + min_p=0.1; Row 1: greedy (inv_temp=0); Row 2: T=1.2, no min_p
    inv_t = torch.tensor([1.0 / 0.8, 0.0, 1.0 / 1.2], dtype = torch.float)
    mp = torch.tensor([math.log(0.1), 0.0, 0.0], dtype = torch.float)

    ds_gpu = {"inv_temp": inv_t.clone(), "minp_log": mp.clone(), "seed": 77}
    ids_g, conf_g, probs_g, idx_g = draft_sample_topk(unary, cands, ds_gpu, return_idx = True)

    ds_cpu = {"inv_temp": inv_t.clone(), "minp_log": mp.clone(), "seed": 77}
    ids_c, conf_c, probs_c, idx_c = draft_sample_topk(unary.cpu(), cands.cpu(), ds_cpu, return_idx = True)

    torch.testing.assert_close(probs_g.cpu(), probs_c, atol = 1e-5, rtol = 0)
    # Greedy row (row 1) must match bit-identically with zero probs
    assert torch.equal(ids_g[1].cpu(), ids_c[1])
    assert torch.equal(idx_g[1].cpu(), idx_c[1])
    assert (probs_g[1] == 0.0).all()
    # Selected ids/conf must match gathered cands/unary at idx_g and have positive prob on sampling rows
    torch.testing.assert_close(ids_g, cands.gather(-1, idx_g.unsqueeze(-1)).squeeze(-1))
    torch.testing.assert_close(conf_g, unary.amax(dim = -1))
    picked_p = probs_g.gather(-1, idx_g.unsqueeze(-1)).squeeze(-1)
    assert (picked_p[0] > 0.0).all() and (picked_p[2] > 0.0).all()


