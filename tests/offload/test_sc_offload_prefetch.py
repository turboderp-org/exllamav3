"""
CPU-only unit tests for sc_offload.DiskPrefetcher and its stream-wrapper hook.

The prefetcher is a background page-cache-warming thread for the disk tier: while one disk
module streams (synchronously, through the shared deferred-load brackets), the thread reads
the successor module's checkpoint byte ranges so the next load hits RAM instead of the disk.
These tests use real temp files and a mocked checkpoint collection (no weights, no GPU): they
assert the byte-range attribution, the successor ordering (forward order, wrap-around),
queue idempotency, the warmed-byte accounting, the failure tolerance, and that the stream
wrapper notifies the prefetcher — and stays untouched without one.
"""

import types

import pytest
import torch

import sc_offload as so

pytestmark = [pytest.mark.nogpu]


class FakeTokenizer:
    def decode(self, ids, decode_special_tokens = True):
        return "x"


def fake_stc(files):
    """A checkpoint-collection stand-in: {path: {key: (start, end)}} -> tensor_file_map + headers."""
    tmap, headers = {}, {}
    for path, tensors in files.items():
        headers[path] = {}
        for key, (s, e) in tensors.items():
            tmap[key] = path
            headers[path][key] = {"data_offsets": [s, e]}
    return types.SimpleNamespace(tensor_file_map = tmap, file_headers = headers)


def mod(key):
    return types.SimpleNamespace(key = key)


def make_files(tmp_path, sizes):
    """Write the temp files; returns {module_key: {path: (start, end)}} layout for fake_stc."""
    files = {}
    for i, (key, size) in enumerate(sizes):
        path = str(tmp_path / f"part{i}.safetensors")
        with open(path, "wb") as f:
            f.write(bytes(range(256)) * (size // 256 + 1))
        # two tensors in one file, overlapping spans -> the prefetcher must merge them
        half = size // 2
        files[path] = {f"{key}.w0": (10, 10 + half), f"{key}.w1": (10 + half, 10 + size)}
    return files


# --- range attribution ---------------------------------------------------------------------

def test_ranges_merge_per_file(tmp_path):
    files = make_files(tmp_path, [("m0", 1000)])
    stc = fake_stc(files)
    ranges = so.DiskPrefetcher._ranges_for(stc, mod("m0"))
    assert len(ranges) == 1
    path, start, end = ranges[0]
    assert path in files and (end - start) == 1000  # merged, not two overlapping spans
    # a tensor of a *different* module never leaks into the ranges
    other = fake_stc({str(tmp_path / "o.safetensors"): {"m9.w": (0, 10)}})
    assert so.DiskPrefetcher._ranges_for(other, mod("m0")) == []


# --- warming behaviour ---------------------------------------------------------------------

def test_warms_successor_in_forward_order(tmp_path):
    files = make_files(tmp_path, [("m0", 1000), ("m1", 2000), ("m2", 3000)])
    stc = fake_stc(files)
    modules = [mod("m0"), mod("m1"), mod("m2")]
    pf = so.DiskPrefetcher(stc, modules, {"m0", "m1", "m2"})
    pf.start()
    # streaming m0 -> warm m1; streaming m1 -> warm m2
    pf.notify_stream("m0")
    pf.notify_stream("m1")
    pf.wait_idle()
    assert pf.warmed_bytes == 2000 + 3000
    pf.stop()


def test_warms_wrap_around(tmp_path):
    files = make_files(tmp_path, [("m0", 1000), ("m1", 2000)])
    stc = fake_stc(files)
    modules = [mod("m0"), mod("m1")]
    pf = so.DiskPrefetcher(stc, modules, {"m0", "m1"})
    pf.start()
    pf.notify_stream("m1")  # successor of the last disk module wraps to the first
    pf.wait_idle()
    assert pf.warmed_bytes == 1000
    pf.stop()


def test_notify_is_idempotent(tmp_path):
    files = make_files(tmp_path, [("m0", 1000), ("m1", 2000)])
    stc = fake_stc(files)
    modules = [mod("m0"), mod("m1")]
    pf = so.DiskPrefetcher(stc, modules, {"m0", "m1"})
    pf.start()
    pf.notify_stream("m0")
    pf.notify_stream("m0")  # same successor already queued -> no double warm
    pf.wait_idle()
    assert pf.warmed_bytes == 2000
    pf.stop()


def test_unknown_module_is_ignored(tmp_path):
    files = make_files(tmp_path, [("m0", 1000)])
    stc = fake_stc(files)
    pf = so.DiskPrefetcher(stc, [mod("m0")], {"m0"})
    pf.start()
    pf.notify_stream("nope")  # not a disk module: no queue, no crash
    pf.wait_idle()
    assert pf.warmed_bytes == 0
    pf.stop()


def test_noop_with_no_disk_modules(tmp_path):
    pf = so.DiskPrefetcher(fake_stc({}), [mod("m0")], set())
    pf.start()
    assert pf._thread is None  # no thread for an empty disk tier
    pf.notify_stream("m0")
    pf.wait_idle()
    pf.stop()
    assert pf.warmed_bytes == 0


def test_missing_file_does_not_kill_thread(tmp_path):
    # a vanished checkpoint file must degrade to a no-op warm, not take down the worker thread
    pf = so.DiskPrefetcher(
        types.SimpleNamespace(tensor_file_map = {"m0.w": "/nonexistent/x.safetensors"},
                              file_headers = {"/nonexistent/x.safetensors": {"m0.w": {"data_offsets": [0, 100]}}}),
        [mod("m0")], {"m0"})
    pf.start()
    pf.notify_stream("m0")  # the only disk module: successor wraps around to itself
    pf.wait_idle()
    assert pf.warmed_bytes == 0
    # the worker survived the failed warm: a second cycle still runs
    pf.notify_stream("m0")
    pf.wait_idle()
    assert pf.warmed_bytes == 0
    pf.stop()


# --- stream-wrapper hook -------------------------------------------------------------------

def test_stream_wrapper_notifies_prefetch():
    calls = []
    pf = types.SimpleNamespace(notify_stream = lambda k: calls.append(k))
    orig = lambda x, params, out_dtype = torch.half: "out"
    m = types.SimpleNamespace(key = "m0", device = None,
                              can_defer_load = lambda: False,
                              load = lambda d: None, unload = lambda: None)
    w = so._make_stream_wrapper(orig, m, "dev", "stc", prefetch = pf)
    assert w("x", "p") == "out"
    assert calls == ["m0"]  # notified once, at stream start


def test_stream_wrapper_without_prefetch_unchanged():
    orig = lambda x, params, out_dtype = torch.half: "out"
    m = types.SimpleNamespace(key = "m0", device = None,
                              can_defer_load = lambda: False,
                              load = lambda d: None, unload = lambda: None)
    w = so._make_stream_wrapper(orig, m, "dev", "stc")  # no prefetch arg -> default None
    assert w("x", "p") == "out"