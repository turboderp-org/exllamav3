from .sampler import Sampler
import math
import os
import torch
from typing_extensions import override
from ...tokenizer import Tokenizer
from ...ext import exllamav3_ext as ext
from ...util import next_power_of_2
from ...util.tensor import buffered_arange
import random
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from ...util import profile_opt
import torch.nn.functional as F

# Collapse eligible sampler stacks into the fused kernel path; EXL3_FUSED_SAMPLER=0 keeps the
# original step-by-step implementation (for testing/validation)
fused_sampler_enable = os.environ.get("EXL3_FUSED_SAMPLER", "1") != "0"

class SS(Enum):
    INIT = 0  # only state.in_logits is valid
    DONE = 1  # finished, state.sample is valid
    LOGITS = 2  # state.logits is valid
    PROBS = 3  # state.probs is valid
    LOGITS_S = 4  # state.logits is valid, state.indices is valid
    PROBS_S = 5  # state.probs is valid but not normalized, indices are valid
    PROBS_N = 6  # state.probs is valid and normalized
    PROBS_N_S = 7  # state.probs is valid and normalized, indices are valid

def clamp(n, smallest, largest):
    return max(smallest, min(n, largest))

def conditional(condition, a, b):
    return a if condition else b

@dataclass
class SamplingState:
    rand_u32: int
    bsz: int
    dim: int
    in_logits: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    sample: torch.Tensor | None = None
    probs: torch.Tensor | None = None
    indices: torch.Tensor | None = None
    past_ids: torch.Tensor | None = None
    tokenizer: Tokenizer | None = None
    state: SS = SS.INIT
    # Logit mask deferred into the fused kernel (fused-only stacks); fused_dim bounds the vocab
    # scan and doubles as the -inf padding of a mask narrower than the logits
    fused_mask: torch.Tensor | None = None
    fused_dim: int | None = None

    def empty_sample(self):
        assert self.sample is None
        return torch.empty((self.bsz, 1), dtype = torch.long, device = self.in_logits.device)

    def empty_probs(self, reuse = True):
        if reuse and self.probs is not None:
            return self.probs
        return torch.empty((self.bsz, self.dim), dtype = torch.float, device = self.in_logits.device)

    def empty_logits(self, reuse = True):
        if reuse and self.logits is not None:
            return self.logits
        return torch.empty((self.bsz, self.dim), dtype = torch.float, device = self.in_logits.device)


class SS_Base:
    def run(self, state: SamplingState):
        raise NotImplementedError()
    def prep(self, in_state: SS):
        return None
    def alt(self):
        return None
    def reqs_past_ids(self):
        return False
    def reqs_torch_seed(self):
        return False


class SS_NoOp(SS_Base):
    """
    Empty sampling step
    """
    def run(self, state: SamplingState):
        pass


class SS_Argmax(SS_Base):
    """
    Final sampling step: select most likely token
    """
    def run(self, state: SamplingState):
        match state.state:
            case SS.INIT:
                state.sample = torch.argmax(state.in_logits, dim = -1)
            case SS.LOGITS:
                state.sample = torch.argmax(state.logits, dim = -1)
            case SS.PROBS | SS.PROBS_N:
                state.sample = torch.argmax(state.probs, dim = -1)
            case SS.LOGITS_S:
                temp = torch.argmax(state.logits, dim = -1)
                state.sample = state.indices[buffered_arange(state.bsz, state.in_logits.device), temp]
            case SS.PROBS_S | SS.PROBS_N_S:
                temp = torch.argmax(state.probs, dim = -1)
                state.sample = state.indices[buffered_arange(state.bsz, state.in_logits.device), temp]
        state.state = SS.DONE


class SS_Sample(SS_Base):
    """
    Final sampling step: categorical sampling, randomly sample from (truncated and/or modified) distribution
    """
    def run(self, state: SamplingState):
        match state.state:
            case SS.INIT:
                state.logits = torch.empty_like(state.in_logits)
                ext.gumbel_noise_f16(state.in_logits, state.logits, state.rand_u32)
                state.sample = torch.argmax(state.logits, dim = -1)
            case SS.LOGITS:
                ext.gumbel_noise_f32(state.logits, state.logits, state.rand_u32)
                state.sample = torch.argmax(state.logits, dim = -1)
            case SS.PROBS | SS.PROBS_N:
                ext.gumbel_noise_log(state.probs, state.probs, state.rand_u32)
                state.sample = torch.argmax(state.probs, dim = -1)
            case SS.LOGITS_S:
                ext.gumbel_noise_f32(state.logits, state.logits, state.rand_u32)
                temp = torch.argmax(state.logits, dim = -1)
                state.sample = state.indices[buffered_arange(state.bsz, state.in_logits.device), temp]
            case SS.PROBS_S | SS.PROBS_N_S:
                ext.gumbel_noise_log(state.probs, state.probs, state.rand_u32)
                temp = torch.argmax(state.probs, dim = -1)
                state.sample = state.indices[buffered_arange(state.bsz, state.in_logits.device), temp]
        state.state = SS.DONE


class SS_Sample_mn(SS_Sample):
    """
    Categorical sampling, but only using torch.multinomial (for testing/validation)
    """
    def run(self, state: SamplingState):
        match state.state:
            case SS.PROBS_N:
                state.sample = torch.multinomial(state.probs, num_samples = 1)
            case SS.PROBS_N_S:
                temp = torch.multinomial(state.probs, num_samples = 1)
                state.sample = state.indices.gather(-1, temp)
            case _:
                raise ValueError("Sampling logic error")
        state.state = SS.DONE

    def prep(self, in_state: SS):
        match in_state:
            case SS.INIT | SS.LOGITS | SS.PROBS | SS.LOGITS_S | SS.PROBS_S:
                return [SS_Normalize]
            case _:
                return None

    def reqs_torch_seed(self):
        return True


class SS_Fused(SS_Base):
    """
    Collapsed terminal step covering the common truncation/temperature/sample stacks in a few
    fused kernel calls, working directly in logit space:

        p_i >= min_p * p_max                    <=>  l_i >= max(l) + ln(min_p)
        softmax(l)^(1/T), renormalized          <=>  softmax(l / T)
        categorical sample from softmax(l / T)  ==   argmax(l_i / T + g_i),  g_i ~ Gumbel(0, 1)

    Top-K and top-P also reduce to a single logit threshold, since every one of these filters
    keeps a top segment of the same ordering. The threshold is found from a deterministic
    fixed-point histogram of the logits (counts for top-K, exp-mass for top-P, normalized over
    the top-K-truncated set), with boundary buckets refined to 1/32768 nat -- finer than fp16
    ULP, so the kept set matches the exact sort-based truncation for fp16 logits, except at ties
    and in the far tail:

    - top-K: tokens tied exactly at the cutoff are all kept rather than truncated in sort order.
      Tokens 32 nats or more below the max (at the filter temperature, relative weight below
      e^-32) are not ordered: when the cutoff falls among them they are dropped, so fewer than
      top_k tokens remain.
    - top-P: the token crossing the cumulative mass is included. When it is tied with other
      tokens, all of the ties stay eligible but are down-weighted together to the number of them
      the sort-order cumulative sum would pass through, so the sample picks uniformly among them
      instead of in sort order.

    Produced by CustomSampler's stack collapse; equivalent to the steps it replaces (same
    Gumbel noise stream for a given rand_u32, up to rounding at exact ties).
    """
    MODE_GREEDY = 0
    MODE_SAMPLE = 1
    MODE_SAMPLE_MINP = 2
    MODE_SAMPLE_FILTERS = 3

    F_TOPK = 1
    F_TOPP = 2
    F_MINP = 4
    F_NSIGMA = 8

    def __init__(
        self,
        mode: int,
        temperature: float = 1.0,
        minp_log: float = 0.0,
        filters: int = 0,
        top_k: int = 0,
        top_p: float = 1.0,
        temp_first: bool = False,
        n_sigma: float = 0.0,
    ):
        self.mode = mode
        self.inv_temp = 1.0 / temperature
        self.minp_log = minp_log
        self.filters = filters
        self.top_k = top_k
        self.top_p = top_p
        self.n_sigma = n_sigma
        # Filters computed on the tempered distribution (temperature before truncation in the
        # stack) weigh the histogram mass with the sampling temperature
        self.inv_temp_filter = self.inv_temp if temp_first else 1.0
        self.workspaces = {}
        self.histograms = {}
        self.rej_ctrls = {}

    def _get_buffers(self, device, bsz: int):
        ws_key = (device, bsz)
        workspace = self.workspaces.get(ws_key)
        if workspace is None:
            workspace = torch.empty(
                (bsz * ext.FUSED_SAMPLER_MAX_BLOCKS * 3,),
                dtype = torch.float,
                device = device,
            )
            self.workspaces[ws_key] = workspace
        histogram = None
        if self.mode == SS_Fused.MODE_SAMPLE_FILTERS:
            histogram = self.histograms.get(ws_key)
            if histogram is None:
                histogram = torch.empty(
                    (bsz * ext.FUSED_SAMPLER_HIST_STRIDE,),
                    dtype = torch.uint8,
                    device = device,
                )
                self.histograms[ws_key] = histogram
        return workspace, histogram

    def run(self, state: SamplingState):
        match state.state:
            case SS.INIT:
                logits = state.in_logits
            case SS.LOGITS:
                logits = state.logits
            case _:
                raise ValueError("Sampling logic error")
        if logits.dtype not in (torch.half, torch.float):
            logits = logits.float()
        if not logits.is_contiguous():
            logits = logits.contiguous()

        workspace, histogram = self._get_buffers(logits.device, state.bsz)

        state.sample = state.empty_sample()
        mask_is_bits = state.fused_mask is not None and state.fused_mask.dtype == torch.int32
        ext.fused_sampler(
            logits,
            None if mask_is_bits else state.fused_mask,
            state.fused_mask if mask_is_bits else None,
            state.sample,
            workspace,
            state.fused_dim or state.dim,
            self.inv_temp,
            self.minp_log,
            state.rand_u32,
            self.mode,
            self.filters,
            self.top_k,
            self.top_p,
            self.inv_temp_filter,
            histogram,
            self.n_sigma,
        )
        state.state = SS.DONE

    def verify_rejection(
        self,
        state: SamplingState,
        draft_ids: torch.Tensor,
        draft_cands: torch.Tensor,
        draft_probs: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Leviathan/Chen top-K rejection verification on state's W rows.
        Returns (2,) int64 on device: [accepted_count, replacement_or_bonus_token]."""
        match state.state:
            case SS.INIT:
                logits = state.in_logits
            case SS.LOGITS:
                logits = state.logits
            case _:
                raise ValueError("Sampling logic error")
        if logits.dtype not in (torch.half, torch.float):
            logits = logits.float()
        if not logits.is_contiguous():
            logits = logits.contiguous()

        dev = logits.device
        workspace, histogram = self._get_buffers(dev, state.bsz)
        rej_ctrl = self.rej_ctrls.get(dev)
        if rej_ctrl is None:
            rej_ctrl = torch.empty((ext.FUSED_SAMPLER_REJ_CTRL_BYTES,), dtype = torch.uint8, device = dev)
            self.rej_ctrls[dev] = rej_ctrl

        out = torch.empty((2,), dtype = torch.long, device = dev)
        mask_is_bits = state.fused_mask is not None and state.fused_mask.dtype == torch.int32
        d_ids = draft_ids.to(dev, dtype = torch.long, non_blocking = draft_ids.is_pinned()).reshape(-1).contiguous()
        n_draft = d_ids.shape[0]
        d_cands = draft_cands.to(dev, dtype = torch.long, non_blocking = draft_cands.is_pinned()).reshape(n_draft, -1).contiguous()
        d_probs = draft_probs.to(dev, dtype = torch.float, non_blocking = draft_probs.is_pinned()).reshape(n_draft, -1).contiguous()
        ext.fused_rejection_verify(
            logits,
            None if mask_is_bits else state.fused_mask,
            state.fused_mask if mask_is_bits else None,
            d_ids,
            d_cands,
            d_probs,
            out,
            workspace,
            rej_ctrl,
            state.fused_dim or state.dim,
            self.inv_temp,
            self.minp_log,
            state.rand_u32,
            self.mode,
            self.filters,
            self.top_k,
            self.top_p,
            self.inv_temp_filter,
            histogram,
            self.n_sigma,
        )
        state.state = SS.DONE
        return out


# Tail patterns that collapse into SS_Fused, matched against the alt()-simplified stack:
#
#     [Temperature?] [TopNSigma?] [MinP?] [TopK?] [TopP?] [Temperature?] (Sample | Argmax)
#
# with at most one temperature step, and the filters in the canonical (ComboSampler) order.
# This covers all the preset samplers. A greedy tail absorbs preceding temperature/truncation
# steps (they never change the top token). Whether temperature precedes or follows the filters
# decides whether they truncate the tempered or the untempered distribution; both reduce to
# logit-space thresholds (top-n-sigma at max(l) - n * std(l), temperature-invariant for T > 0;
# min-P at max(l) + ln(min_p), scaled by T when tempered; top-K/top-P through the histogram
# select with mass at the filter temperature).

def _match_fused_tail(tail: list) -> SS_Fused | None:
    if not tail:
        return None
    last = tail[-1]
    if type(last) not in (SS_Sample, SS_Argmax):
        return None
    pre = tail[:-1]
    if any(isinstance(s, SS_Temperature) and s.temperature <= 0.0 for s in pre):
        return None

    if type(last) is SS_Argmax:
        if all(type(s) in (SS_Temperature, SS_TopNSigma, SS_MinP, SS_TopK, SS_TopP) for s in pre):
            return SS_Fused(SS_Fused.MODE_GREEDY)
        return None

    # At most one temperature step, leading or trailing the filter sequence
    temp_first = False
    temperature = 1.0
    if pre and type(pre[0]) is SS_Temperature:
        temp_first = True
        temperature = pre[0].temperature
        pre = pre[1:]
    if pre and type(pre[-1]) is SS_Temperature:
        if temp_first:
            return None
        temperature = pre[-1].temperature
        pre = pre[:-1]

    # Filters must be a subsequence of (TopNSigma, MinP, TopK, TopP)
    sig = tuple(type(s) for s in pre)
    order = (SS_TopNSigma, SS_MinP, SS_TopK, SS_TopP)
    pos = -1
    for t in sig:
        if t not in order or order.index(t) <= pos:
            return None
        pos = order.index(t)

    n_sigma = next((s.n_sigma for s in pre if type(s) is SS_TopNSigma), None)
    min_p = next((s.min_p for s in pre if type(s) is SS_MinP), None)
    top_k = next((s.top_k for s in pre if type(s) is SS_TopK), None)
    top_p = next((s.top_p for s in pre if type(s) is SS_TopP), None)

    # Degenerate truncations keep only the top token
    if top_k == 1 or top_p == 0.0:
        return SS_Fused(SS_Fused.MODE_GREEDY)

    minp_log = (temperature if temp_first else 1.0) * math.log(min_p) if min_p else 0.0
    filters = (
        (SS_Fused.F_NSIGMA if n_sigma is not None else 0) |
        (SS_Fused.F_MINP if min_p is not None else 0) |
        (SS_Fused.F_TOPK if top_k is not None else 0) |
        (SS_Fused.F_TOPP if top_p is not None else 0)
    )

    if top_k is None and top_p is None:
        if min_p is None and n_sigma is None:
            return SS_Fused(SS_Fused.MODE_SAMPLE, temperature)
        return SS_Fused(
            SS_Fused.MODE_SAMPLE_MINP,
            temperature,
            minp_log,
            filters,
            n_sigma = n_sigma or 0.0,
        )

    return SS_Fused(
        SS_Fused.MODE_SAMPLE_FILTERS,
        temperature,
        minp_log,
        filters,
        top_k or 0,
        top_p if top_p is not None else 1.0,
        temp_first,
        n_sigma or 0.0,
    )


class SS_Temperature(SS_Base):
    """
    Modify distribution with temperature scaling
    """
    def __init__(self, temperature: float):
        self.temperature = temperature

    def run(self, state: SamplingState):
        match state.state:
            case SS.INIT:
                state.logits = state.in_logits.float()
                state.logits /= self.temperature
                state.state = SS.LOGITS
            case SS.LOGITS:
                state.logits /= self.temperature
            case SS.PROBS | SS.PROBS_N:
                state.probs.pow_(1.0 / self.temperature)
                state.state = SS.PROBS
            case SS.LOGITS_S:
                state.logits /= self.temperature
            case SS.PROBS_S | SS.PROBS_N_S:
                state.probs.pow_(1.0 / self.temperature)
                state.state = SS.PROBS_S

    def alt(self):
        if self.temperature == 1.0:
            return SS_NoOp()
        return None


class SS_Normalize(SS_Base):
    """
    Normalize distribution
    """
    def run(self, state: SamplingState):
        match state.state:
            case SS.INIT:
                state.probs = torch.softmax(state.in_logits.float(), dim = -1)
                state.state = SS.PROBS_N
            case SS.LOGITS:
                state.probs = torch.softmax(state.logits, dim = -1)
                state.state = SS.PROBS_N
            case SS.PROBS:
                state.probs /= state.probs.sum(dim = -1, keepdim = True)
                state.state = SS.PROBS_N
            case SS.LOGITS_S:
                state.probs = torch.softmax(state.logits, dim = -1)
                state.state = SS.PROBS_N_S
            case SS.PROBS_S:
                state.probs /= state.probs.sum(dim = -1, keepdim = True)
                state.state = SS.PROBS_N_S
            case SS.PROBS_N | SS.PROBS_N_S:
                pass


class SS_Sort(SS_Base):
    """
    Sort tokens by descending probability.
    """
    def run(self, state: SamplingState):
        match state.state:
            case SS.INIT:
                logits = state.in_logits.to(torch.float, copy = True)
                state.logits, state.indices = torch.sort(logits, dim = -1, descending = True)
                state.state = SS.LOGITS_S
            case SS.LOGITS:
                state.logits, state.indices = torch.sort(state.logits, dim = -1, descending = True)
                state.state = SS.LOGITS_S
            case SS.PROBS:
                state.probs, state.indices = torch.sort(state.probs, dim = -1, descending = True)
                state.state = SS.PROBS_S
            case SS.PROBS_N:
                state.probs, state.indices = torch.sort(state.probs, dim = -1, descending = True)
                state.state = SS.PROBS_N_S
            case SS.LOGITS_S | SS.PROBS_S | SS.PROBS_N_S:
                pass


class SS_TopK(SS_Base):
    """
    Mask out all but the top K most likely tokens
    """
    def __init__(self, top_k: int):
        assert isinstance(top_k, int) or top_k.is_integer(), "top_k value must be integer"
        self.top_k = int(top_k)

    def run(self, state: SamplingState):
        match state.state:
            case SS.PROBS_S | SS.PROBS_N_S:
                state.probs[..., self.top_k:] = 0.0
                state.state = SS.PROBS_S
            case SS.LOGITS_S:
                state.logits[..., self.top_k:] = -float("inf")
            case _:
                raise ValueError("Sampling logic error")

    def prep(self, in_state: SS):
        match in_state:
            case SS.INIT | SS.LOGITS | SS.PROBS | SS.PROBS_N:
                return [SS_Sort]
            case _:
                return None

    def alt(self):
        if self.top_k < 1:
            return SS_NoOp()
        return None


class SS_TopP(SS_Base):
    """
    Identify the smallest set of top tokens with a cumulative probability of at least P (the token whose
    probability crosses P is included), mask out all remaining tokens
    """
    def __init__(self, top_p: float):
        self.top_p = top_p
        assert 0.0 <= top_p <= 1.0

    def run(self, state: SamplingState):
        match state.state:
            case SS.PROBS_N_S:
                # Keep each token whose preceding mass is still short of P
                cumsum = state.probs.cumsum(dim = -1)
                mask = (cumsum - state.probs) < self.top_p
                state.probs[..., 1:] *= mask[..., 1:]
                state.state = SS.PROBS_S
            case _:
                raise ValueError("Sampling logic error")

    def prep(self, in_state: SS):
        match in_state:
            case SS.PROBS_N:
                return [SS_Sort]
            case SS.INIT | SS.LOGITS | SS.PROBS:
                return [SS_Normalize, SS_Sort]
            case SS.LOGITS_S | SS.PROBS_S:
                return [SS_Normalize]
            case _:
                return None

    def alt(self):
        if self.top_p == 1.0:
            return SS_NoOp()
        return None


class SS_MinP(SS_Base):
    """
    Mask out all tokens whose probability is less than the top token's probability times min_p
    """
    def __init__(self, min_p: float):
        self.min_p = min_p
        assert 0.0 <= min_p <= 1.0

    def run(self, state: SamplingState):
        match state.state:
            case SS.PROBS_N:
                threshold = state.probs.amax(dim = -1, keepdim = True) * self.min_p
                mask = state.probs >= threshold
                state.probs *= mask
                state.state = SS.PROBS
            case SS.PROBS_N_S:
                threshold = state.probs[:, :1] * self.min_p
                mask = state.probs >= threshold
                state.probs *= mask
                state.state = SS.PROBS_S
            case _:
                raise ValueError("Sampling logic error")

    def prep(self, in_state: SS):
        match in_state:
            case SS.INIT | SS.LOGITS | SS.PROBS | SS.LOGITS_S | SS.PROBS_S:
                return [SS_Normalize]
            case _:
                return None

    def alt(self):
        if self.min_p == 0.0:
            return SS_NoOp()
        return None


class SS_TopNSigma(SS_Base):
    """
    Top-n-sigma: mask out all tokens whose logit is more than n standard deviations below the top logit.
    Statistics cover only finite logits (excluding masked, banned, and padded tokens) using population
    standard deviation (matching llama.cpp's top_n_sigma). The kept set is invariant to positive
    temperature scaling, so the step gives the same result before or after SS_Temperature. Values of
    n <= 0 (or inf) disable the step.
    """
    def __init__(self, n_sigma: float):
        assert not math.isnan(n_sigma), "n_sigma must not be NaN"
        self.n_sigma = float(n_sigma)

    def run(self, state: SamplingState):
        match state.state:
            case SS.INIT:
                in_logits = state.in_logits
                state.logits = torch.empty_like(in_logits, dtype = torch.float)
                state.state = SS.LOGITS
            case SS.LOGITS | SS.LOGITS_S:
                in_logits = state.logits
            case _:
                raise ValueError("Sampling logic error")
        if in_logits.dtype not in (torch.half, torch.float):
            in_logits = in_logits.float()
        if not in_logits.is_contiguous():
            in_logits = in_logits.contiguous()
        ext.top_n_sigma(in_logits, state.logits, self.n_sigma)

    def alt(self):
        if self.n_sigma <= 0.0 or math.isinf(self.n_sigma):
            return SS_NoOp()
        return None


class TokenMask:
    """
    Boolean mask over the vocabulary selecting a fixed set of token IDs with per device and
    vocabulary size caching.
    """
    def __init__(self, token_ids):
        self.token_ids = sorted({int(t) for t in token_ids})
        self.masks = {}

    def get(self, dim: int, device: torch.device) -> torch.Tensor:
        key = (dim, device)
        mask = self.masks.get(key)
        if mask is None:
            mask = torch.zeros((dim,), dtype = torch.bool, device = device)
            # IDs outside the vocabulary would be out of bounds for the mask
            ids = [t for t in self.token_ids if 0 <= t < dim]
            if ids:
                mask[torch.tensor(ids, dtype = torch.long, device = device)] = True
            self.masks[key] = mask
        return mask


class SS_BanTokens(SS_Base):
    """
    Mask out a fixed set of token IDs
    """
    def __init__(self, token_ids: list[int]):
        self.mask = TokenMask(token_ids)

    def run(self, state: SamplingState):
        match state.state:
            case SS.INIT:
                state.logits = state.in_logits.to(torch.float, copy = True)
                state.logits.masked_fill_(self.mask.get(state.dim, state.logits.device), -float("inf"))
                state.state = SS.LOGITS
            case SS.LOGITS:
                state.logits.masked_fill_(self.mask.get(state.dim, state.logits.device), -float("inf"))
            case SS.LOGITS_S:
                mask = self.mask.get(state.dim, state.logits.device)
                state.logits.masked_fill_(mask[state.indices], -float("inf"))
            case SS.PROBS | SS.PROBS_N:
                state.probs.masked_fill_(self.mask.get(state.dim, state.probs.device), 0.0)
                state.state = SS.PROBS
            case SS.PROBS_S | SS.PROBS_N_S:
                mask = self.mask.get(state.dim, state.probs.device)
                state.probs.masked_fill_(mask[state.indices], 0.0)
                state.state = SS.PROBS_S

    def alt(self):
        if not self.mask.token_ids:
            return SS_NoOp()
        return None


class LogitBias:
    """
    Additive per-token logit bias vector with per (vocab size, device) caching. Token IDs outside
    the vocabulary are ignored.
    """
    def __init__(self, logit_bias: dict[int, float]):
        # keep finite biases and -inf (a hard ban); drop 0, nan and any value that
        # overflows float32 to +inf (which would poison softmax and crash sampling).
        # The bound is checked in float32 since the bias vector is float32; -inf and
        # large negatives fall through as bans.
        f32_max = torch.finfo(torch.float32).max
        self.logit_bias = {
            int(t): float(v) for t, v in logit_bias.items()
            if float(v) != 0.0 and float(v) == float(v) and float(v) <= f32_max
        }
        self.vectors = {}

    def get(self, dim: int, device: torch.device) -> torch.Tensor:
        key = (dim, device)
        vector = self.vectors.get(key)
        if vector is None:
            vector = torch.zeros((dim,), dtype = torch.float, device = device)
            items = [(t, v) for t, v in self.logit_bias.items() if 0 <= t < dim]
            if items:
                ids = torch.tensor([t for t, _ in items], dtype = torch.long, device = device)
                vals = torch.tensor([v for _, v in items], dtype = torch.float, device = device)
                vector[ids] = vals
            self.vectors[key] = vector
        return vector


class SS_LogitBias(SS_Base):
    """
    Add a fixed per-token bias to the logits, OAI style (the logit_bias sampler parameter). Must be
    among the first steps in the sampler chain, before the logits are transformed. A bias of
    -inf bans a token; zero, nan and +inf biases are ignored.
    """
    def __init__(self, logit_bias: dict[int, float]):
        self.bias = LogitBias(logit_bias)

    def run(self, state: SamplingState):
        match state.state:
            case SS.INIT:
                state.logits = state.in_logits.to(torch.float, copy = True)
                state.logits += self.bias.get(state.dim, state.logits.device)
            case SS.LOGITS:
                state.logits += self.bias.get(state.dim, state.logits.device)
            case _:
                raise ValueError("Sampling logic error")
        state.state = SS.LOGITS

    def alt(self):
        if not self.bias.logit_bias:
            return SS_NoOp()
        return None


@lru_cache(10)
def xtc_default_protected_token_ids(tokenizer: Tokenizer) -> frozenset[int]:
    """
    Default set of token IDs for SS_XTC to leave in place, being every piece containing a newline
    plus every extended token. Matches ExLlamaV2Sampler.get_default_xtc_mask_tokens in exllamav2.
    """
    pieces = tokenizer.get_id_to_piece_list(include_special_tokens = True)
    protected = {t for t, piece in enumerate(pieces) if "\n" in piece}
    protected.update(tokenizer.extended_id_to_piece.keys())
    return frozenset(protected)


class SS_XTC(SS_Base):
    """
    Exclude Top Choices. Of the tokens reaching the threshold probability, all but the least likely
    one are excluded with probability p. Protected token IDs are held out of consideration.

    The step averages the two outcomes of the exclusion, weighted by p. A categorical final step
    then samples from exactly the distribution a random exclusion would give, while SS_Argmax
    returns a fixed token where a random exclusion would alternate between two.

    Matches xtc_cpu in exllamav2. The original XTC sampler and llama.cpp draw the outcome once per
    sampler call and truncate the distribution.
    """
    def __init__(
        self,
        probability: float,
        threshold: float,
        protected_token_ids: frozenset[int] | list[int] | None = None,
        tokenizer: Tokenizer | None = None,
    ):
        """
        :param probability:
            Probability of the exclusion happening. 0.0 disables the step, 1.0 makes it always happen
        :param threshold:
            Minimum probability for a token to be considered for exclusion. Values above 0.5 make the step
            a no-op, since at most one token can exceed half the total probability
        :param protected_token_ids:
            Token IDs removed from the candidate set before the exclusion is chosen
        :param tokenizer:
            Used to derive a default set of protected IDs when protected_token_ids is None. Ignored if
            protected_token_ids is given. The default set comes from xtc_default_protected_token_ids and
            covers every token whose piece contains a newline plus every token in Tokenizer.extended_id_to_piece
        """
        self.probability = probability
        self.threshold = threshold
        assert 0.0 <= probability <= 1.0
        assert 0.0 <= threshold <= 1.0
        if protected_token_ids is None and tokenizer is not None:
            protected_token_ids = xtc_default_protected_token_ids(tokenizer)
        self.protected = TokenMask(protected_token_ids) if protected_token_ids else None

    def run(self, state: SamplingState):
        match state.state:
            case SS.PROBS_N_S:
                pass
            case _:
                raise ValueError("Sampling logic error")

        # The probabilities are normalized and sorted descending, so at most 1/threshold of them
        # can reach the threshold and those are the first ones
        k = state.dim if self.threshold <= 0.0 else min(state.dim, int(1.0 / self.threshold) + 1)
        probs = state.probs[:, :k]

        qualifies = probs >= self.threshold
        if self.protected is not None:
            protected = self.protected.get(state.dim, probs.device)
            qualifies &= ~protected[state.indices[:, :k]]

        # Sorted descending, so the last qualifying position in a row is its least likely one
        counts = qualifies.sum(dim = -1, keepdim = True)
        excluded = qualifies & (qualifies.cumsum(dim = -1) < counts)

        # Averaged over the two outcomes of the roll, an excluded token is scaled by (1 - p) and
        # every other token by (1 + p * m / (1 - m)), for excluded mass m. Multiplying only the
        # excluded tokens, by the ratio of those two factors, is proportional to that average and
        # leaves the result unnormalized
        x_mass = (probs * excluded).sum(dim = -1, keepdim = True)
        scale = (1.0 - self.probability) / (1.0 + self.probability * x_mass / (1.0 - x_mass))
        probs *= torch.where(excluded, scale, torch.ones_like(scale))
        state.state = SS.PROBS_S

    def prep(self, in_state: SS):
        match in_state:
            case SS.PROBS_N:
                return [SS_Sort]
            case SS.INIT | SS.LOGITS | SS.PROBS:
                return [SS_Normalize, SS_Sort]
            case SS.LOGITS_S | SS.PROBS_S:
                return [SS_Normalize]
            case _:
                return None

    def alt(self):
        # Two tokens cannot both exceed half the total probability, so above that threshold there
        # is never more than one token to choose between
        if self.probability == 0.0 or self.threshold > 0.5:
            return SS_NoOp()
        return None


class SS_RepP(SS_Base):
    """
    Apply Transformers style repetition penalties based on past token IDs. Must be the first step in sampler
    chain.
    """
    def __init__(
        self,
        rep_p: float = 1.0,
        sustain_range: int = int(10e7),
        decay_range: int = 0
    ):
        """
        :param rep_p:
            Multiplicative penalty. rep_p = 1.0 means no penalty. Positive logits are divided by this value and
            negative ones are multiplied by it. Recreates the method from the Transformers generate() pipeline,
            following https://arxiv.org/pdf/1909.05858.pdf which relies on the assumption that logits output
            straight from the model are "centered" around zero.
         :param sustain_range:
            Number of most recent past tokens over which to apply full penalty
        :param decay_range:
            Number tokens (after sustain_range) over which the penalty gradually fades out
        """
        self.rep_p = rep_p
        self.sustain_range = sustain_range
        self.decay_range = decay_range

    def run(self, state: SamplingState):
        match state.state:
            case SS.INIT:
                state.logits = torch.empty_like(state.in_logits, dtype = torch.float)
                ext.apply_rep_pens(
                    state.in_logits,
                    state.logits,
                    state.past_ids,
                    self.rep_p,
                    self.sustain_range,
                    self.decay_range
                )
            case SS.LOGITS:
                ext.apply_rep_pens(
                    state.logits,
                    state.logits,
                    state.past_ids,
                    self.rep_p,
                    self.sustain_range,
                    self.decay_range
                )
            case _:
                raise ValueError("Sampling logic error")
        state.state = SS.LOGITS

    def alt(self):
        if self.rep_p == 1.0 or self.sustain_range + self.decay_range <= 0:
            return SS_NoOp()
        return None

    def reqs_past_ids(self):
        return True


class SS_PresFreqP(SS_Base):
    """
    Apply OAI-style presence and frequency penalties based on past token IDs. Must be the first step in the
    sampler chain.
    """
    def __init__(
        self,
        pres_p: float = 0.0,
        freq_p: float = 0.0,
        sustain_range: int = int(10e7),
        decay_range: int = 0
    ):
        """
        :param pres_p:
            Additive penalty, OAI style. 0.0 means no penalty. Added to logit once if a token appears in
            past_ids
        :param freq_p:
            Additive penalty, OAI style. 0.0 means no penalty. Added to logit for every time a token is
            encountered in past_ids
         :param sustain_range:
            Number of most recent past tokens over which to apply full penalty
        :param decay_range:
            Number tokens (after sustain_range) over which the penalty gradually fades out
        """
        self.pres_p = pres_p
        self.freq_p = freq_p
        self.sustain_range = sustain_range
        self.decay_range = decay_range

    def run(self, state: SamplingState):
        match state.state:
            case SS.INIT:
                state.logits = torch.empty_like(state.in_logits, dtype = torch.float)
                ext.apply_pres_freq_pens(
                    state.in_logits,
                    state.logits,
                    state.past_ids,
                    self.pres_p,
                    self.freq_p,
                    self.sustain_range,
                    self.decay_range
                )
            case SS.LOGITS:
                ext.apply_pres_freq_pens(
                    state.logits,
                    state.logits,
                    state.past_ids,
                    self.pres_p,
                    self.freq_p,
                    self.sustain_range,
                    self.decay_range
                )
            case _:
                raise ValueError("Sampling logic error")
        state.state = SS.LOGITS

    def alt(self):
        if (self.pres_p == 0.0 and self.freq_p == 0.0) or self.sustain_range + self.decay_range <= 0:
            return SS_NoOp()
        return None

    def reqs_past_ids(self):
        return True


@lru_cache(64)
def dry_sequence_breaker_tokens(
    tokenizer: Tokenizer,
    sequence_breakers: tuple[str, ...]
) -> frozenset[int]:
    """
    Resolve sequence breaker strings for SS_DRY to token IDs, being every token whose piece
    contains one of the strings. llama.cpp resolves breaker strings the same way for its
    single-token breakers (get_overlapping_token_sequences); the multi-token restart sequences
    it additionally builds from partially overlapping tokens are not supported here.
    """
    pieces = tokenizer.get_id_to_piece_list(include_special_tokens = True)
    return frozenset(
        t for t, piece in enumerate(pieces) if any(s in piece for s in sequence_breakers)
    )


@lru_cache(10)
def dry_default_sequence_breaker_tokens(tokenizer: Tokenizer) -> frozenset[int]:
    """
    Default set of sequence breaker token IDs for SS_DRY, being every piece containing one of
    the characters .,!?<>[](){}\\n\\t" plus every extended token. Matches
    ExLlamaV2Sampler.get_dry_default_sequence_breaker_tokens in exllamav2.
    """
    breakers = dry_sequence_breaker_tokens(tokenizer, tuple('.,!?<>[](){}\n\t"'))
    return frozenset(breakers | set(tokenizer.extended_id_to_piece.keys()))


# llama.cpp equivalent FLOAT_MAX_LOG: ln of the largest float32
_DRY_FLOAT_MAX_LOG = 88.7228391

# Matches at or beyond the exponent clamp all produce the same penalty, so the match scan stops
# there. _DRY_MATCH_CAP bounds the scan where the clamp cannot (dry_base near 1)
_DRY_MATCH_CAP = 2048


@lru_cache(10)
def _dry_default_breaker_mask(tokenizer: Tokenizer) -> TokenMask | None:
    """
    Default breaker set for a tokenizer as a shared TokenMask, so samplers built without
    explicit breakers resolve them per tokenizer at sampling time.
    """
    ids = dry_default_sequence_breaker_tokens(tokenizer)
    return TokenMask(ids) if ids else None


def _dry_max_exponent(base: float) -> int:
    """
    llama.cpp's exponent clamp: FLOAT_MAX_LOG / log(dry_base) computed entirely in float32,
    truncated to int, with 0 (no clamp) for bases too close to 1. The float32 arithmetic decides
    which side of the truncation the quotient lands on: base = 2.0 gives exactly 128 in float32
    where float64 gives 127.99999998 -> 127.
    """
    base_f = torch.tensor(base, dtype = torch.float)
    if not (base_f > torch.tensor(1.000001, dtype = torch.float)).item():
        return 0
    return int(torch.tensor(_DRY_FLOAT_MAX_LOG, dtype = torch.float) / base_f.log())


class SS_DRY(SS_Base):
    """
    Apply the DRY (Don't Repeat Yourself) repetition penalty based on past token IDs. Must be one
    of the first steps in the sampler chain, before the logits are transformed.

    A token that would extend a sequence already seen in the context is penalized by
    multiplier * base ** (match_length - allowed_length), subtracted from its logit, where
    match_length is the length of the longest context suffix whose earlier repetition the token
    would continue. The matching semantics and the float32 exponent clamp follow llama.cpp's
    llama_sampler_dry_apply (ported to koboldcpp-derived runtimes by pi6am; the scheme was
    designed by p-e-w), with two divergences:

    - sequence breakers are single tokens, where llama.cpp additionally builds multi-token
      restart sequences from partially overlapping tokens;
    - the match scan stops where the penalty stops changing, at allowed_length plus llama.cpp's
      exponent clamp. For dry_base so close to 1 that llama.cpp applies no clamp (at most
      1.000001) it stops at 2048 tokens instead, so a longer verbatim repeat is penalized as a
      2048-token one; at those bases the penalty grows by at most 0.2% per further 2048 tokens.

    The parameter surface follows exllamav2, including dry_range = 0 meaning the whole context.
    exllamav2's own DRY is a different algorithm (an occurrence-counting trie), so outputs are not
    expected to match it.

    One kernel launch per sampled token (ext.dry_penalty) on the logits device; past_ids are
    uploaded first if they live on the host. The scan is O(window) comparisons per token for
    ordinary text and at most O(window * min(window, scan limit)) for a context that is one long
    verbatim repeat, where the scan limit is allowed_length plus the clamp (2048 without one).
    """
    def __init__(
        self,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 2,
        dry_range: int = 0,
        dry_sequence_breakers: frozenset[int] | set[int] | list[int] | None = None,
        tokenizer: Tokenizer | None = None,
    ):
        """
        :param dry_multiplier:
            Scale of the penalty. 0.0 disables the step. Negative values are not accepted (they
            would reward repetition)
        :param dry_base:
            Base of the exponential penalty growth per token of match length. Values below 1.0
            disable the step, matching llama.cpp
        :param dry_allowed_length:
            Longest repeated sequence that goes unpenalized; a token extending a repeat beyond
            this length is penalized
        :param dry_range:
            Number of most recent past tokens to consider. 0 or negative considers the whole
            context, following the exllamav2 convention for this parameter
        :param dry_sequence_breakers:
            Token IDs that repeated sequences cannot span, so that e.g. punctuation or chat
            template markers do not count as repetition. Breaker tokens are never penalized.
            None derives the default set via dry_default_sequence_breaker_tokens, from the
            tokenizer given here or from the one passed to forward() at sampling time (the
            generator passes its tokenizer); pass an empty set to disable breakers. Custom
            breaker strings resolve to IDs via dry_sequence_breaker_tokens
        :param tokenizer:
            Used to derive the default breaker set when dry_sequence_breakers is None. Ignored
            if dry_sequence_breakers is given
        """
        assert dry_multiplier >= 0.0, "dry_multiplier must be non-negative"
        assert isinstance(dry_allowed_length, int) or dry_allowed_length.is_integer(), \
            "dry_allowed_length must be integer"
        assert dry_allowed_length >= 0, "dry_allowed_length must be non-negative"
        assert isinstance(dry_range, int) or dry_range.is_integer(), "dry_range must be integer"
        # With no explicit breakers and no tokenizer bound here, the default set is resolved
        # per tokenizer at sampling time instead
        self.default_breakers = dry_sequence_breakers is None and tokenizer is None
        if dry_sequence_breakers is None and tokenizer is not None:
            dry_sequence_breakers = dry_default_sequence_breaker_tokens(tokenizer)
        # llama.cpp stores dry_multiplier and dry_base as float32 and computes the penalty from
        # the rounded values; round here so identical settings give identical penalties
        self.dry_multiplier = float(torch.tensor(dry_multiplier, dtype = torch.float))
        self.dry_base = float(torch.tensor(dry_base, dtype = torch.float))
        self.dry_allowed_length = int(dry_allowed_length)
        self.dry_range = int(dry_range)
        self.max_exponent = _dry_max_exponent(self.dry_base)
        self.breakers = TokenMask(dry_sequence_breakers) if dry_sequence_breakers else None

    def run(self, state: SamplingState):
        match state.state:
            case SS.INIT:
                in_logits = state.in_logits
                state.logits = torch.empty_like(in_logits, dtype = torch.float)
            case SS.LOGITS:
                in_logits = state.logits
            case _:
                raise ValueError("Sampling logic error")
        breakers = self.breakers
        if self.default_breakers and state.tokenizer is not None:
            breakers = _dry_default_breaker_mask(state.tokenizer)
        assert state.past_ids is not None, "SS_DRY requires past token IDs"
        assert state.past_ids.shape[0] == state.bsz
        device = in_logits.device
        past_ids = state.past_ids
        if past_ids.device != device:
            past_ids = past_ids.to(device, non_blocking = past_ids.is_pinned())
        n_ws = state.bsz * state.dim
        scratch = torch.full((n_ws + state.bsz,), -1, dtype = torch.int32, device = device)
        ext.dry_penalty(
            in_logits,
            state.logits,
            past_ids.contiguous(),
            breakers.get(state.dim, device) if breakers is not None else None,
            scratch[:n_ws],
            scratch[n_ws:],
            self.dry_multiplier,
            self.dry_base,
            self.dry_allowed_length,
            self.dry_range,
            self.max_exponent,
            _DRY_MATCH_CAP,
        )
        state.state = SS.LOGITS

    def alt(self):
        if self.dry_multiplier == 0.0 or self.dry_base < 1.0:
            return SS_NoOp()
        return None

    def reqs_past_ids(self):
        return True


class SS_AdaptiveP(SS_Base):
    """
    Implements Adaptive-P sampler. Maintains state but does not remember past states (keeps future state in case
    of rollback).
    """
    def __init__(
        self,
        target: float = 1.0,
        decay: float = 0.0
    ):
        self.target = target
        self.decay = decay
        clamped_decay = max(min(decay, 0.99), 0.0)
        self.weighted_sum = target / (1.0 - clamped_decay)
        self.total_weight = 1.0 / (1.0 - clamped_decay)

        self.DISTRIBUTION_WIDTH = 0.3
        self.PEAK_LOGIT_VALUE = 5.0
        self.SHARPNESS = 10.0
        self.INV_WIDTH = 1.0 / self.DISTRIBUTION_WIDTH

        # self.log = []

    def run(self, state: SamplingState):
        match state.state:
            case SS.PROBS_N_S:
                target = clamp(self.target, 0.0, 1.0)
                adapted_target = conditional(
                    self.total_weight == 0.0,
                    target,
                    2.0 * target - (self.weighted_sum / self.total_weight)
                )
                adapted_target = clamp(adapted_target, 0.0, 1.0)

                state.logits = torch.empty_like(state.in_logits, dtype = torch.float)
                ext.adaptivep_gumbel_noise_f32(
                    state.probs,
                    state.logits,
                    state.rand_u32,
                    adapted_target,
                    self.INV_WIDTH,
                    self.PEAK_LOGIT_VALUE,
                    self.SHARPNESS
                )

                temp = torch.argmax(state.logits, dim = -1)
                state.sample = state.indices[buffered_arange(state.bsz, state.in_logits.device), temp]
                sampled_prob = state.probs[buffered_arange(state.bsz, state.in_logits.device), temp]   # per row; see log below

                # self.log.append((adapted_target, sampled_prob))
                # if len(self.log) == 300:
                #     print("\n\n\n")
                #     s = 0
                #     for i, (a, b) in enumerate(self.log):
                #         s += b
                #         m = s / (i + 1)
                #         print(f"{i};{a};{b};{m}")
                #     print("\n\n\n")

                self.weighted_sum = sampled_prob + self.decay * self.weighted_sum
                self.total_weight = 1.0 + self.decay * self.total_weight
            case _:
                raise ValueError("Sampling logic error")
        state.state = SS.DONE

    def prep(self, in_state: SS):
        match in_state:
            case SS.INIT | SS.LOGITS | SS.PROBS | SS.LOGITS_S | SS.PROBS_S:
                return [SS_Normalize, SS_Sort]
            case _:
                return None

    def alt(self):
        if self.target == 1.0:
            return SS_NoOp()
        return None


class CustomSampler(Sampler):
    def __init__(
        self,
        steps: list[SS_Base]
    ):
        super().__init__()

        # Simplify the stack (identity steps become no-ops), then collapse an eligible tail
        # into the fused kernel step. Leading penalty and ban steps are kept as-is; they feed
        # fp32 logits to the fused step, which already accepts -inf entries from the logit mask
        # and the padded vocabulary region. Ineligible stacks fall through to the step-by-step
        # path.
        simplified = []
        for step in steps:
            alt = step.alt()
            if alt:
                step = alt
            if isinstance(step, SS_NoOp):
                # A step is only replaced by SS_NoOp when it is a mathematical identity
                # (temperature 1.0, top_k < 1, top_p 1.0, min_p 0, rep_p 1.0, empty mask...),
                # so it can neither need the past ids nor a torch seed. Reading the flags off
                # the *original* step would otherwise keep reqs_past_ids True for the default
                # TabbyAPI sampler stack, costing a full-context H2D upload per token.
                continue
            self.reqs_past_ids = self.reqs_past_ids or step.reqs_past_ids()
            self.reqs_torch_seed = self.reqs_torch_seed or step.reqs_torch_seed()
            simplified.append(step)

        head = []
        fused_tail = None
        if fused_sampler_enable:
            i = 0
            while i < len(simplified) and type(simplified[i]) in (SS_RepP, SS_PresFreqP, SS_DRY, SS_BanTokens, SS_LogitBias):
                i += 1
            fused_tail = _match_fused_tail(simplified[i:])
            if fused_tail is not None:
                head = simplified[:i]

        if fused_tail is not None:
            self.steps = head + [fused_tail]
            self.fused_only = not head
        else:
            self.steps = []
            self.fused_only = False
            state = SS.INIT
            for step in simplified:
                prep_steps = step.prep(state)
                if prep_steps:
                    for prep_step in prep_steps:
                        self.steps.append(prep_step())
                self.steps.append(step)

        self.is_greedy = (
            type(self).forward is CustomSampler.forward
            and len(self.steps) == 1
            and (
                type(self.steps[0]) is SS_Argmax
                or (type(self.steps[0]) is SS_Fused and self.steps[0].mode == SS_Fused.MODE_GREEDY)
            )
        )
        self.inv_temp = 0.0
        if not self.is_greedy:
            for step in self.steps:
                if isinstance(step, SS_Fused) and step.mode != SS_Fused.MODE_GREEDY:
                    self.inv_temp = float(step.inv_temp)
                elif isinstance(step, SS_Temperature) and step.temperature > 0.0:
                    self.inv_temp = 1.0 / float(step.temperature)
            if self.inv_temp == 0.0 and any(isinstance(step, SS_Sample) for step in self.steps):
                # Temperature 1.0 simplifies to SS_NoOp before collapsing
                self.inv_temp = 1.0


    def draft_sample_spec(self) -> tuple[float, float] | None:
        """Return (inv_temp, minp_log) if this sampler supports exact top-K rejection verification,
        else None (greedy or non-SS_Fused terminal step)."""
        if self.is_greedy or type(self).forward is not CustomSampler.forward or not self.steps:
            return None
        tail = self.steps[-1]
        if type(tail) is not SS_Fused or tail.mode not in (
            SS_Fused.MODE_SAMPLE,
            SS_Fused.MODE_SAMPLE_MINP,
            SS_Fused.MODE_SAMPLE_FILTERS,
        ):
            return None
        has_minp = bool(tail.filters & SS_Fused.F_MINP)
        return tail.inv_temp, (tail.minp_log if has_minp else 0.0)


    def _prepare_fused_state(
        self,
        logits: torch.Tensor,
        sequence_ids: torch.Tensor | None,
        rand_u32: int | None,
        tokenizer: Tokenizer | None,
        logit_mask: torch.Tensor | None,
    ) -> SamplingState:
        if tokenizer is not None and tokenizer.actual_vocab_size < logits.shape[-1]:
            logits[..., tokenizer.actual_vocab_size:] = -float("inf")

        if rand_u32 is None:
            rand_u32 = random.randint(0, (1<<32) - 1)
        else:
            if self.reqs_torch_seed:
                torch.manual_seed(rand_u32)
                random.seed(rand_u32)

        dim = logits.shape[-1]
        bsz = logits.numel() // dim

        mask_is_bits = logit_mask is not None and logit_mask.dtype == torch.int32
        mask_width = None
        if logit_mask is not None:
            mask_width = logit_mask.shape[-1] * 32 if mask_is_bits else logit_mask.shape[-1]

        fused_mask = None
        fused_dim = None
        if (
            self.fused_only and
            (logit_mask is None or (
                (logit_mask.dtype == torch.half or mask_is_bits) and
                logit_mask.is_contiguous() and
                (logit_mask.shape[0] == 1 or
                    (logit_mask.shape[0] == bsz and (mask_is_bits or logit_mask.shape[-1] == dim)))
            ))
        ):
            fused_dim = dim
            if tokenizer is not None:
                fused_dim = min(fused_dim, tokenizer.actual_vocab_size)
            if logit_mask is not None:
                fused_mask = logit_mask.view(logit_mask.shape[0], -1)
                fused_dim = min(fused_dim, mask_width)
        elif mask_is_bits:
            masked = torch.empty_like(logits.view(bsz, dim))
            ext.apply_logit_bitmask(logits.view(bsz, dim), masked, logit_mask)
            logits = masked
        elif logit_mask is not None:
            pad = logits.shape[-1] - logit_mask.shape[-1]
            if pad > 0:
                logit_mask = F.pad(logit_mask, (0, pad), value = float("-inf"))
            logits = logits + logit_mask

        return SamplingState(
            rand_u32 = rand_u32,
            dim = dim,
            bsz = bsz,
            in_logits = logits.view(bsz, dim),
            past_ids = sequence_ids,
            tokenizer = tokenizer,
            fused_mask = fused_mask,
            fused_dim = fused_dim,
        )


    @torch.inference_mode
    def verify_rejection(
        self,
        logits: torch.Tensor,
        draft_ids: torch.Tensor,
        draft_cands: torch.Tensor,
        draft_probs: torch.Tensor,
        rand_u32: int | None = None,
        tokenizer: Tokenizer | None = None,
        logit_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Batched exact top-K rejection verification for fused_only samplers over W rows.
        Returns (2,) int64 on device: [accepted_count, replacement_or_bonus_token]."""
        state = self._prepare_fused_state(logits, None, rand_u32, tokenizer, logit_mask)
        return self.steps[-1].verify_rejection(state, draft_ids, draft_cands, draft_probs)


    @override
    @torch.inference_mode
    def forward(
        self,
        logits,
        sequence_ids: torch.Tensor | None = None,
        rand_u32: int | None = None,
        tokenizer: Tokenizer | None = None,
        logit_mask: torch.Tensor | None = None,
        return_state: bool = False,
        draft_verify: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ):
        out_shape = logits.shape[:-1]
        state = self._prepare_fused_state(logits, sequence_ids, rand_u32, tokenizer, logit_mask)

        if draft_verify is not None and type(self.steps[-1]) is SS_Fused and self.steps[-1].mode >= 1:
            for ss in self.steps[:-1]:
                assert state.state != SS.DONE, "Sampling logic error"
                ss.run(state)
            draft_ids, draft_cands, draft_probs = draft_verify
            out = self.steps[-1].verify_rejection(state, draft_ids, draft_cands, draft_probs)
            state.sample = out[1:2].view(1, 1)
        else:
            for ss in self.steps:
                assert state.state != SS.DONE, "Sampling logic error"
                ss.run(state)
        assert return_state or state.state == SS.DONE, "Sampling logic error"

        return state if return_state else state.sample.view(out_shape)


# ----------------------------------------------------------------------------------------------
# Shared top-K draft sampling helpers (used across lm_head_argmax, DFlash2, standalone draft)
# ----------------------------------------------------------------------------------------------

DRAFT_SAMPLE_K = 16


def draft_sample_topk(
    unary: torch.Tensor,            # (bsz, rows, K) float32
    cands: torch.Tensor,            # (bsz, rows, K) int64
    draft_sample: dict,             # {"inv_temp": (bsz,) fp32, "minp_log": (bsz,) fp32}
    return_idx: bool = False,
):
    """Sample draft tokens from top-K (unary, cands) per row using each row's (inv_temp, minp_log).
    Rows with inv_temp <= 0 stay greedy (probs zeroed). Returns (ids, conf, probs[, idx])."""
    dev = unary.device
    bsz, rows, k = unary.shape
    cache_key = ("_dev", dev)
    cached = draft_sample.get(cache_key)
    if cached is not None:
        inv_t, mp = cached
    else:
        inv_t = draft_sample["inv_temp"]
        mp = draft_sample["minp_log"]
        if inv_t.device != dev:
            inv_t = inv_t.to(dev, non_blocking = inv_t.is_pinned())
        if mp.device != dev:
            mp = mp.to(dev, non_blocking = mp.is_pinned())
        inv_t = inv_t.contiguous()
        mp = mp.contiguous()
        draft_sample[cache_key] = (inv_t, mp)

    if unary.is_cuda and k <= 32:
        u_c = unary.float().contiguous()
        c_c = cands.long().contiguous()
        ids = torch.empty((bsz, rows), dtype = torch.long, device = dev)
        conf = torch.empty((bsz, rows), dtype = torch.float, device = dev)
        probs = torch.empty((bsz, rows, k), dtype = torch.float, device = dev)
        idx = torch.empty((bsz, rows), dtype = torch.long, device = dev)
        seed = int(draft_sample.get("seed", 0))
        draft_sample["seed"] = (seed + 1) & 0xFFFFFFFF
        ext.draft_topk_sample(u_c, c_c, inv_t, mp, ids, conf, probs, idx, seed)
        if return_idx:
            return ids, conf, probs, idx
        return ids, conf, probs

    inv_t3 = inv_t.view(bsz, 1, 1)
    mp3 = mp.view(bsz, 1, 1)
    is_samp = (inv_t > 0.0).view(bsz, 1)

    u = unary.float()
    max_u = u.max(dim = -1, keepdim = True).values
    keep = (mp3 >= 0.0) | (u >= max_u + mp3)
    scaled = torch.where(keep, (u - max_u) * inv_t3.clamp_min(0.0), u.new_full((), -float("inf")))
    probs = torch.softmax(scaled, dim = -1)
    probs = torch.where(is_samp.unsqueeze(-1), probs, torch.zeros_like(probs))

    cdf = probs.cumsum(dim = -1)
    rnd = torch.rand((bsz, rows, 1), dtype = torch.float, device = dev)
    samp_idx = (cdf >= rnd).to(torch.int32).argmax(dim = -1)
    p_pick = probs.gather(-1, samp_idx.unsqueeze(-1)).squeeze(-1)
    greedy_idx = u.argmax(dim = -1)
    idx = torch.where(is_samp & (p_pick > 0.0), samp_idx, greedy_idx)

    ids = cands.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    conf = u.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    if return_idx:
        return ids, conf, probs, idx
    return ids, conf, probs


def draft_sample_logits(
    logits: torch.Tensor,           # (bsz, rows, V) half or float
    draft_sample: dict,
    vocab_limit: int | None = None,
    suppress_token_id: int | None = None,
    k: int = DRAFT_SAMPLE_K,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-K draft sample from full logits, using ext.dflash2_topk on CUDA when eligible.
    Returns (ids, conf, cands, probs)."""
    bsz, rows, dim = logits.shape
    vlim = min(vocab_limit, dim) if vocab_limit else dim
    k_eff = min(k, vlim)
    use_cuda_topk = (
        ext.HAS_DFLASH2
        and logits.is_cuda
        and logits.dtype in (torch.half, torch.float)
        and logits.stride(-1) == 1
        and (logits.stride(1) * logits.element_size()) % 16 == 0
        and k_eff in (8, 16, 32)
        and suppress_token_id is None
        and vlim <= 524288
    )
    if use_cuda_topk:
        unary = torch.empty((bsz, rows, k_eff), dtype = torch.float, device = logits.device)
        cands = torch.empty((bsz, rows, k_eff), dtype = torch.long, device = logits.device)
        ext.dflash2_topk(logits, vlim, 1.0, 0.0, unary, cands)
    else:
        sub = logits[..., :vlim].float()
        if suppress_token_id is not None and suppress_token_id < sub.shape[-1]:
            sub = sub.clone()
            sub[..., suppress_token_id] = float("-inf")
        unary, cands = torch.topk(sub, k_eff, dim = -1, sorted = False)
    ids, conf, probs = draft_sample_topk(unary, cands, draft_sample)
    return ids, conf, cands, probs