"""
KLD/ppl measurement against the cached reference logits.
"""

import math
import os

import torch

from exllamav3.util.measures import compute_kl_div, compute_target_log_probs

from .data import load_tensor, save_tensors

# One bf16 unit roundoff of multiplicative noise per element per layer. The measured floor is
# insensitive to the exact scale (it plateaus), so this needs no careful calibration.
BF16_ROUNDING_EPS = 2 ** -9

CONF_BUCKETS = [(0.00, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 0.95), (0.95, 1.01)]

# Bumped when the per-model measurement set changes; invalidates cached KLD results without
# invalidating the (expensive) cached reference logits. v3: bpw convention unified across
# engines (biases/router gates excluded, tied-head fallback). v4: per-token KLD vectors saved
# as a sidecar so histograms of (KLD - noise floor) can pair tokens across passes. v5: sidecars
# stored fp32 (fp16 flushed sub-6e-8 KLDs to zero, censoring the near-exact-reproduction tail
# that in-domain trace data surfaces).
# v6: conversation-clustered 95% bootstrap CI on trace runs carrying per-row conversation IDs.
METRICS_VERSION = 6


def _cluster_bootstrap_ci95(
    kl_rows: list[torch.Tensor],
    groups: list,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, int] | None:
    """Cluster-bootstrap 95% CI for token-weighted mean KLD, resampling whole groups."""
    if len(kl_rows) != len(groups):
        return None
    by_group: dict = {}
    for kl_r, g in zip(kl_rows, groups):
        flat = kl_r.reshape(-1).to(torch.float64)
        finite = torch.isfinite(flat)
        if not finite.any():
            continue
        s, c = by_group.get(g, (0.0, 0.0))
        by_group[g] = (s + flat[finite].sum().item(), c + float(finite.sum().item()))
    n_groups = len(by_group)
    if n_groups < 2:
        return None
    g_sums = torch.tensor([v[0] for v in by_group.values()], dtype = torch.float64)
    g_cnts = torch.tensor([v[1] for v in by_group.values()], dtype = torch.float64)
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, n_groups, (n_boot, n_groups), generator = gen)
    means = g_sums[idx].sum(dim = 1) / g_cnts[idx].sum(dim = 1)
    q = torch.quantile(means, torch.tensor([0.025, 0.975], dtype = torch.float64))
    return float(q[0].item()), float(q[1].item()), n_groups


class DiffStats:
    """Accumulates ppl over the model's own logits, and (if a reference store is given) KLD vs
    the reference, per-token, bucketed by the reference's top-token probability."""

    def __init__(
        self,
        ids: torch.Tensor,
        ranges: list,
        vocab_size: int,
        ref_store: str | None,
        groups: list | None = None,
    ):
        self.ids = ids
        self.ranges = ranges          # per row: (a, b) - score logits positions [a, b)
        self.vocab_size = vocab_size
        self.ref_store = ref_store
        self.groups = groups
        self.logprob_sum = 0.0
        self.logprob_count = 0
        self.total_count = 0
        self.kl_toks = []
        self.conf_toks = []

    def __call__(self, r: int, logits: torch.Tensor):
        a, b = self.ranges[r]
        logits = logits[:, a:b, :].float()
        logits.clamp_(min = -200.0)

        # ppl on own logits. Non-finite positions (a model NaN-ing on some input, e.g. fp16
        # overflow in a backend) are excluded and counted rather than poisoning the aggregate
        targets = self.ids[r, a + 1:b].view(1, -1).to(logits.device)
        lp = compute_target_log_probs(logits[:, :-1, :], targets, min(self.vocab_size, logits.shape[-1]))
        finite = torch.isfinite(lp)
        self.logprob_sum += lp[finite].sum().item()
        self.logprob_count += finite.sum().item()
        self.total_count += targets.numel()

        # kld vs reference
        if self.ref_store:
            ref = load_tensor(os.path.join(self.ref_store, f"row_{r:06d}.safetensors"), "logits")
            ref = ref.to(logits.device).float()
            vs = min(self.vocab_size, logits.shape[-1], ref.shape[-1])
            kl = compute_kl_div(logits.squeeze(0), ref.squeeze(0), vs)
            self.kl_toks.append(kl.flatten().float().cpu())
            del ref

    def load_conf(self):
        conf = load_tensor(os.path.join(self.ref_store, "conf.safetensors"), "conf")
        self.conf_toks = [conf.flatten().float()]

    def kl_vector(self) -> torch.Tensor | None:
        """Per-token KLD over all rows in test order (non-finite values included), for the
        (KLD - noise floor) histogram, which pairs tokens across passes"""
        return torch.cat(self.kl_toks) if self.kl_toks else None

    def results(self) -> dict:
        res = {}
        if self.total_count:
            nf_share = 1.0 - self.logprob_count / self.total_count
            if nf_share > 0.0:
                res["nonfinite_share"] = nf_share
        if self.logprob_count:
            res["ppl"] = math.exp(-self.logprob_sum / self.logprob_count)
        if self.kl_toks:
            self.load_conf()
            kl = torch.cat(self.kl_toks)
            conf = torch.cat(self.conf_toks)
            assert kl.numel() == conf.numel()
            finite = torch.isfinite(kl)
            if finite.any():
                klf = kl[finite]
                res.update({
                    "kld": klf.mean().item(),
                    "kld_median": klf.median().item(),
                    "kld_p10": klf.quantile(0.1).item(),
                    "kld_p25": klf.quantile(0.25).item(),
                    "kld_p75": klf.quantile(0.75).item(),
                    "kld_p90": klf.quantile(0.9).item(),
                    "kld_p99": klf.quantile(0.99).item(),
                    "kld_buckets": [
                        {
                            "conf_range": [lo, min(hi, 1.0)],
                            "share": ((conf >= lo) & (conf < hi)).float().mean().item(),
                            "mean": kl[finite & (conf >= lo) & (conf < hi)].mean().item()
                                if (finite & (conf >= lo) & (conf < hi)).any() else None,
                            "median": kl[finite & (conf >= lo) & (conf < hi)].median().item()
                                if (finite & (conf >= lo) & (conf < hi)).any() else None,
                        }
                        for lo, hi in CONF_BUCKETS
                    ],
                })
                if self.groups is not None:
                    ci = _cluster_bootstrap_ci95(self.kl_toks, self.groups)
                    if ci is not None:
                        res["kld_ci95"] = [ci[0], ci[1]]
                        res["kld_ci95_groups"] = ci[2]
        return res


def save_reference_row(store_dir: str, r: int, logits: torch.Tensor, rng: tuple, conf_rows: list):
    logits = logits[:, rng[0]:rng[1], :].float()
    logits.clamp_(min = -200.0)
    # reference top-token probability per position, for the confidence buckets
    l2 = logits.squeeze(0)
    confs = []
    for a in range(0, l2.shape[0], 256):
        c = l2[a:a + 256]
        confs.append((c.max(dim = -1).values - c.logsumexp(dim = -1)).exp().cpu())
    conf_rows.append(torch.cat(confs))
    save_tensors(
        os.path.join(store_dir, f"row_{r:06d}.safetensors"),
        {"logits": logits.half().cpu()},
    )


def print_stats(label: str, res: dict):
    if "ppl" not in res:
        print(f" -- {label:24}   INVALID (all logits non-finite; model broken under this backend)")
        return
    line = f" -- {label:24}   ppl {res['ppl']:9.4f}"
    if "kld" in res:
        ci = res.get("kld_ci95")
        ci_str = f"   95%ci [{ci[0]:.6f}, {ci[1]:.6f}]" if ci else ""
        line += f"   kld {res['kld']:.6f}{ci_str}   median {res['kld_median']:.6f}   p90 {res['kld_p90']:.6f}   p99 {res['kld_p99']:.6f}"
    if res.get("nonfinite_share"):
        line += f"   !! {100 * res['nonfinite_share']:.1f}% non-finite tokens excluded"
    print(line)
    if "kld_buckets" in res:
        for b in res["kld_buckets"]:
            if b["mean"] is None:
                continue
            lo, hi = b["conf_range"]
            print(
                f"      ref conf [{lo:4.2f}, {hi:4.2f}): {100 * b['share']:5.1f}% of tokens"
                f"   mean {b['mean']:.6f}   median {b['median']:.6f}"
            )
