"""
Streaming detection of generation loops: the model repeating the same span of text, exactly or nearly, with nothing
else happening in between, for as long as it is allowed to run.

Approach
--------
A repetition is found from recurring k-grams (k consecutive tokens) rather than by testing every possible period.
Each token's k-gram is hashed (rolling hash) and looked up in a table of recent k-gram positions; the distance to an
earlier occurrence is a candidate period p. A *run* tracks one candidate period: token t matches the run when the same
k-gram also ended at t - m*p for some m in 1..max_mult, with p allowed to drift by tol*p (insertions and deletions in
the copies). Matching against up to max_mult copies back lets an edit in the previous copy be bridged by the copy
before it. A run ends after `gap` consecutive unmatched tokens, so new text between repetitions (commentary, other
work) of more than `gap` tokens breaks it.

A run is reported as a loop when all of these hold:
  - it spans min_reps periods and min_len tokens (exact repetition: exact_reps periods and exact_len tokens)
  - at least min_frac of its tokens matched, and its recent match rate (exponential average over about one period)
    is at least min_recent, so a run that has turned into mostly new content stops qualifying
  - it is not transcribing distinct prompt items (see prime()): when the differences between copies are prompt
    content that has not been generated before, the copies are e.g. answer options being compared, not a loop. The
    exemption lapses two periods after the last such token, so cycling through the same items again is a loop
  - over a tiny vocabulary (fewer than DIVERSE_MIN distinct tokens recently: DNA written one base per token, mostly
    empty boards), k-grams recur at short distances by structure alone; only exact repetition, or near-exact
    repetition sustained for lowdiv_len tokens, counts there

What it does not distinguish: a long list of nearly identical items whose only difference is an index (boilerplate
code, JSON objects sharing a long field) has the same form as a runaway enumeration. The defaults require eight
repetitions spanning at least 8192 tokens for anything short of exact repetition, which leaves room for such lists
at the cost of detecting real loops later.

Cost
----
Implemented in C++ (exllamav3_ext/generator/loop_detect.cpp) with O(1) amortized per token. Tables are allocated
lazily on first feed() and grow on demand from ~20 KiB up to ~2.6 MiB at the default max_period = 32768; prompt
Bloom indexing in prime() is deferred until an active candidate run actually checks prompt membership.
"""

from __future__ import annotations

import torch

from ..ext import exllamav3_ext as ext

EXACT_RATE = 0.995                  # recent match rate counted as exact repetition
NEAR_EXACT_RATE = 0.97              # ... as near-exact (tiny-vocabulary text)
DIVERSE_WINDOW = 256                # tokens examined for vocabulary diversity (at most)
DIVERSE_MIN = 12                    # distinct tokens for text to count as varied
PROMPT_BLOOM_BITS = 16              # Bloom filter bits per prompt token
PROMPT_SOURCED_MIN = 4              # prompt-sourced differences before a run counts as transcription


class LoopDetector:

    def __init__(
        self,
        k: int = 6,
        max_period: int = 32768,
        min_reps: int = 8,
        min_len: int = 8192,
        exact_reps: int = 4,
        exact_len: int = 1024,
        tol: float = 0.05,
        gap: int = 24,
        max_mult: int = 3,
        min_frac: float = 0.5,
        min_recent: float = 0.75,
        lowdiv_len: int = 2400,
        prompt_frac: float = 0.25,
        max_runs: int = 8,
        ways_pos: int = 4,
    ):
        """
        :param k:
            k-gram length in tokens. Matches are judged on k-grams, so an edit makes up to k tokens unmatched
        :param max_period:
            Longest repeating unit, in tokens, that can be detected
        :param min_reps:
            Repetitions (periods spanned) before an approximate loop is reported
        :param min_len:
            Minimum length in tokens of an approximate loop before it is reported
        :param exact_reps:
            Repetitions before an exact loop (recent match rate >= EXACT_RATE) is reported
        :param exact_len:
            Minimum length in tokens of an exact loop before it is reported
        :param tol:
            Allowed drift of the period between copies, as a fraction of the period
        :param gap:
            Consecutive unmatched tokens that end a run (new text between repetitions)
        :param max_mult:
            Number of copies back a k-gram may match
        :param min_frac:
            Minimum fraction of matched tokens over the run
        :param min_recent:
            Minimum recent match rate (exponential average over about one period)
        :param lowdiv_len:
            Length a near-exact loop over a tiny vocabulary must reach before it is reported
        :param prompt_frac:
            Fraction of a run's unmatched tokens that must be new prompt content for it to count as transcription
        :param max_runs:
            Candidate periods tracked at once
        :param ways_pos:
            Recent positions remembered per k-gram
        """
        self.k = k
        self.max_period = max_period
        self.min_reps = min_reps
        self.min_len = min_len
        self.exact_reps = exact_reps
        self.exact_len = exact_len
        self.tol = tol
        self.gap = gap
        self.max_mult = max_mult
        self.min_frac = min_frac
        self.min_recent = min_recent
        self.lowdiv_len = lowdiv_len
        self.prompt_frac = prompt_frac
        self.max_runs = max_runs
        self.ways_pos = ways_pos

        self._impl = ext.BC_LoopDetector(
            k = k,
            max_period = max_period,
            min_reps = min_reps,
            min_len = min_len,
            exact_reps = exact_reps,
            exact_len = exact_len,
            tol = tol,
            gap = gap,
            max_mult = max_mult,
            min_frac = min_frac,
            min_recent = min_recent,
            lowdiv_len = lowdiv_len,
            prompt_frac = prompt_frac,
            max_runs = max_runs,
            ways_pos = ways_pos,
        )

    @property
    def detected(self) -> bool:
        """True once a loop has been reported (detection latches until reset())"""
        return self._impl.detected()

    @property
    def detected_at(self) -> int | None:
        v = self._impl.detected_at
        return None if v < 0 else v

    @property
    def period(self) -> int | None:
        v = self._impl.period
        return None if v < 0 else v

    @property
    def primed(self) -> bool:
        """True if prime() has been called (Bloom filter may still be deferred until needed)"""
        return self._impl.primed()

    @property
    def _t(self) -> int:
        return self._impl.t

    def reset(self):
        """Clear all state, keeping the configuration (the prompt must be primed again)"""
        self._impl.reset()

    def prime(self, prompt_ids: list[int] | torch.Tensor):
        """
        Index the prompt's k-grams (Bloom filter, three probes). Call once before feeding generated tokens. Without a
        prompt, the transcription exemption is inactive and everything else works as usual. Bloom construction is
        deferred until an active candidate run first queries prompt membership.

        :param prompt_ids:
            Token IDs of the context the generation continues from
        """
        if isinstance(prompt_ids, torch.Tensor):
            self._impl.prime_tensor(prompt_ids)
        else:
            self._impl.prime_list(list(prompt_ids))

    def feed(self, token: int) -> bool:
        """
        Observe one generated token.

        :return:
            True if a loop has been detected (at this token or earlier)
        """
        return self._impl.feed(int(token))

    def feed_many(self, tokens: list[int] | torch.Tensor) -> list[int] | None:
        """
        Observe several generated tokens.

        :return:
            [index of the token at which the loop was detected, counted over all tokens fed], or None
        """
        if isinstance(tokens, torch.Tensor):
            hit = self._impl.feed_many_tensor(tokens)
        else:
            hit = self._impl.feed_many_list(list(tokens))
        return None if hit is None else [hit]
