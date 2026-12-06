from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from testlib.repo_scripts import load_repo_script


pytestmark = pytest.mark.nogpu


def measure(monkeypatch, args, warmup = False):
    perf = load_repo_script("eval/perf.py")
    monkeypatch.setattr(perf, "cuda_sync_active", lambda: None)
    monkeypatch.setattr(perf, "workload_ids", lambda position, length: (position, length))
    monkeypatch.setattr(perf, "Timer", lambda: nullcontext(SimpleNamespace(interval = 1.0)))
    chunks = []
    states = []
    freed_states = []

    def prefill(ids, params):
        start = params["past_len"]
        assert ids[0] == start + (0 if warmup else args.max_length)
        chunks.append((start, ids[1]))

    def get_test_state(start):
        states.append(start)
        return SimpleNamespace(free = lambda: freed_states.append(start))

    model = SimpleNamespace(caps = {"recurrent_states": True}, pipeline = None, prefill = prefill)
    cache = SimpleNamespace(get_test_state = get_test_state)
    results = perf.measure_prefill(args, model, cache, warmup = warmup)
    assert freed_states == states
    return results, chunks, states


@pytest.mark.parametrize("max_length, tail", [
    (1280, [(1024, 256)]),
    (1536, [(1024, 512)]),
    (1792, [(1024, 512), (1536, 256)]),
    (2048, [(1024, 512), (1536, 512)]),
])
def test_prefill_reuses_last_measured_prefix(monkeypatch, max_length, tail):
    args = SimpleNamespace(chunk_size = 512, max_length = max_length, short_prefill = False)
    results, chunks, states = measure(monkeypatch, args)

    assert list(results) == [256, 512, 1024, max_length]
    assert states == [0, 0, 512, 1024]
    assert chunks == [(0, 256), (0, 512), (512, 512), *tail]
    assert results[max_length] == pytest.approx(max_length / 3)


def test_prefill_below_reuse_threshold_starts_from_zero(monkeypatch):
    args = SimpleNamespace(chunk_size = 512, max_length = 768, short_prefill = False)
    results, chunks, states = measure(monkeypatch, args)

    assert states == [0, 0, 0]
    assert chunks == [(0, 256), (0, 512), (0, 512), (512, 256)]
    assert results[768] == 768


@pytest.mark.parametrize("warmup, expected_starts", [(False, [0, 256, 512]), (True, [0])])
def test_first_prefill_starts_from_zero_with_small_chunks(monkeypatch, warmup, expected_starts):
    args = SimpleNamespace(chunk_size = 128, max_length = 1024, short_prefill = False)
    _, chunks, states = measure(monkeypatch, args, warmup)

    assert states == expected_starts
    assert chunks[:2] == [(0, 128), (128, 128)]


@pytest.mark.parametrize("chunk_size, starts, durations", [
    (64, [127, 128], [2, 3]),
    (128, [0, 128], [1, 2]),
    (512, [0, 0], [1, 1]),
])
@pytest.mark.parametrize("warmup", [False, True])
def test_short_prefill_preserves_previously_measured_half(monkeypatch, chunk_size, starts, durations, warmup):
    args = SimpleNamespace(chunk_size = chunk_size, max_length = 512, short_prefill = True)
    results, _, states = measure(monkeypatch, args, warmup)

    assert states[255:257] == starts
    assert results[255] == pytest.approx(255 / durations[0])
    assert results[256] == pytest.approx(256 / durations[1])
