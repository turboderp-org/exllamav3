"""
Deterministic Philox 4x32-10 tape seed for Zero-Entropy Speculation (arXiv:2612.25280).

Derives a stateless per-position uint32 sampler seed from (request_seed, position).
Because the existing Gumbel-max sampler kernels (gumbel.cu / sampling_fused.cu)
already expand rand_u32 via cuRAND Philox keyed by (rand_u32, vocab_index),
deriving rand_u32 from (seed, position) makes plain decode and multi-position
speculative verification pick the exact same Gumbel-max race winner at every position.
"""

from dataclasses import dataclass

__all__ = ["PhiloxKey", "philox4x32_10", "tape_rand_u32"]

# Philox 4x32-10 constants (Random123, Salmon et al.)
_M0 = 0xD2511F53
_M1 = 0xCD9E8D57
_W0 = 0x9E3779B9
_W1 = 0xBB67AE85
_MASK32 = 0xFFFFFFFF


@dataclass(frozen=True)
class PhiloxKey:
    lo: int
    hi: int = 0

    @classmethod
    def from_seed(cls, seed: int) -> "PhiloxKey":
        seed &= (1 << 64) - 1
        return cls(lo=seed & _MASK32, hi=(seed >> 32) & _MASK32)


def philox4x32_10(counter: tuple[int, int, int, int], key: PhiloxKey) -> tuple[int, int, int, int]:
    """One Philox 4x32-10 block: 4-word counter + 2-word key -> 4 uint32 words."""
    c0, c1, c2, c3 = (x & _MASK32 for x in counter)
    k0, k1 = key.lo & _MASK32, key.hi & _MASK32
    for _ in range(10):
        p0, p1 = _M0 * c0, _M1 * c2
        hi0, lo0 = (p0 >> 32) & _MASK32, p0 & _MASK32
        hi1, lo1 = (p1 >> 32) & _MASK32, p1 & _MASK32
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
        k0 = (k0 + _W0) & _MASK32
        k1 = (k1 + _W1) & _MASK32
    return c0, c1, c2, c3


def tape_rand_u32(seed: int, position: int) -> int:
    """Stateless per-position rand_u32 for the Gumbel-max sampler kernels."""
    if position < 0:
        raise ValueError("position must be non-negative")
    return philox4x32_10((position, 0, 1, 0), PhiloxKey.from_seed(seed))[0]
