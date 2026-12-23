"""Unit tests for Philox 4x32-10 tape seed derivation (CPU-only, stdlib-only)."""

import pytest
from exllamav3.generator.sampler.tape import PhiloxKey, philox4x32_10, tape_rand_u32


def test_philox_known_vector_and_determinism():
    # Random123 Philox 4x32-10 reference vector for counter=(0,0,0,0), key=(0,0)
    out = philox4x32_10((0, 0, 0, 0), PhiloxKey(0, 0))
    assert out == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)
    assert philox4x32_10((0, 0, 0, 0), PhiloxKey(0, 0)) == out


def test_tape_rand_u32_deterministic_and_varied():
    vals = [tape_rand_u32(42, pos) for pos in range(16)]
    assert vals == [tape_rand_u32(42, pos) for pos in range(16)]
    assert len(set(vals)) == 16
    assert all(0 <= v < (1 << 32) for v in vals)
    assert tape_rand_u32(42, 0) != tape_rand_u32(43, 0)


def test_tape_rand_u32_handles_64bit_and_negative_seeds():
    v1 = tape_rand_u32((1 << 63) + 7, 3)
    v2 = tape_rand_u32(-1, 3)
    assert 0 <= v1 < (1 << 32)
    assert 0 <= v2 < (1 << 32)
    assert v1 != v2


def test_tape_rand_u32_rejects_negative_position():
    with pytest.raises(ValueError):
        tape_rand_u32(42, -1)
