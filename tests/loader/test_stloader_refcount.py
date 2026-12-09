"""
Ref-counted page-cache eviction and merge-gap bounds for stloader (stloader.cpp / safetensors.py):

1. Concurrent readers (SafetensorsCollection + clone_reader / retain) sharing a shard must not
   trigger POSIX_FADV_DONTNEED until the last reader finishes, and must drop each file once.
2. stloader_cuda_engine must not bridge across skipped ColdPool .trellis payloads (>= 128 KiB)
   when loading adjacent small .suh/.svh metadata tensors.
"""

import ctypes
import mmap
import os

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.loader import SafetensorsCollection


def _resident_pages(path: str) -> int:
    libc = ctypes.CDLL("libc.so.6", use_errno = True)
    page_size = os.sysconf("SC_PAGE_SIZE")
    size = os.path.getsize(path)
    n_pages = (size + page_size - 1) // page_size
    fd = os.open(path, os.O_RDONLY)
    try:
        mm = mmap.mmap(fd, size, access = mmap.ACCESS_READ)
        try:
            arr = np.frombuffer(mm, dtype = np.uint8)
            addr = arr.ctypes.data
            vec = (ctypes.c_ubyte * n_pages)()
            rc = libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(size), vec)
            assert rc == 0, f"mincore failed: errno={ctypes.get_errno()}"
            return sum(1 for b in vec if (b & 1))
        finally:
            del arr
            mm.close()
    finally:
        os.close(fd)


def _read_proc_rchar() -> int:
    with open("/proc/self/io", "r", encoding = "utf-8") as f:
        for line in f:
            if line.startswith("rchar:"):
                return int(line.split()[1])
    raise RuntimeError("rchar not found in /proc/self/io")


@pytest.mark.nogpu
@pytest.mark.platform("linux")
def test_refcounted_single_drop(tmp_path, monkeypatch):
    fn = str(tmp_path / "model.safetensors")
    save_file(
        {
            "a": torch.arange(1024 * 1024, dtype = torch.int32),
            "b": torch.arange(1024 * 1024, dtype = torch.int32),
        },
        fn,
    )

    drop_calls = []
    close_drop_flags = []
    orig_drop = ext.stloader_drop_file_cache
    orig_close = ext.stloader_close_file

    def tracked_drop(path):
        drop_calls.append(path)
        return orig_drop(path)

    def tracked_close(handles, drop_cache = True):
        close_drop_flags.append(bool(drop_cache))
        return orig_close(handles, drop_cache)

    monkeypatch.setattr(ext, "stloader_drop_file_cache", tracked_drop)
    monkeypatch.setattr(ext, "stloader_close_file", tracked_close)

    stc = SafetensorsCollection(str(tmp_path))
    clone = stc.clone_reader()
    stc.retain()

    # Load tensor 'a' on parent; pages become resident in OS page cache.
    ta = stc.get_tensor("a", "cpu", no_defer = True)
    assert ta.numel() == 1024 * 1024
    assert _resident_pages(fn) > 0

    # Parent releases and closes while clone + retain are active: must NOT drop page cache yet.
    stc.release_file(fn)
    stc.close()
    assert drop_calls == []
    assert all(flag is False for flag in close_drop_flags)

    # Clone reads 'b' and closes while retain is still held: still must NOT drop page cache.
    tb = clone.get_tensor("b", "cpu", no_defer = True)
    assert tb.numel() == 1024 * 1024
    clone.close()
    assert drop_calls == []
    assert all(flag is False for flag in close_drop_flags)

    # Last retain releases: stloader_drop_file_cache runs strictly once.
    stc.release_retain()
    assert drop_calls == [fn]


@pytest.mark.nogpu
@pytest.mark.platform("linux")
def test_inode_refcount_guards_concurrent_open_handles(tmp_path):
    fn = str(tmp_path / "model.safetensors")
    save_file({"w": torch.arange(4096, dtype = torch.int32)}, fn)

    h1 = ext.stloader_open_file(fn)
    h2 = ext.stloader_open_file(fn)
    # Closing h1 with drop_cache=True while h2 is open must keep refcount > 0 cleanly, then h2 closes.
    ext.stloader_close_file(h1, True)
    ext.stloader_drop_file_cache(fn)
    ext.stloader_close_file(h2, True)
    ext.stloader_drop_file_cache(fn)


@pytest.mark.platform("linux")
def test_stloader_no_coldpool_gap_bridging(tmp_path, device):
    tensors = {}
    for i in range(16):
        tensors[f"e.{i}.suh"] = torch.ones(2048, dtype = torch.float16)         # 4 KiB
        tensors[f"e.{i}.trellis"] = torch.ones(131072, dtype = torch.int16)    # 256 KiB skipped ColdPool gap
        tensors[f"e.{i}.svh"] = torch.ones(512, dtype = torch.float16)          # 1 KiB
    save_file(tensors, str(tmp_path / "model.safetensors"))

    stc = SafetensorsCollection(str(tmp_path))
    rchar0 = _read_proc_rchar()
    stc.begin_deferred_load()
    loaded = []
    for i in range(16):
        loaded.append(stc.get_tensor(f"e.{i}.suh", device))
        loaded.append(stc.get_tensor(f"e.{i}.svh", device))
    stc.end_deferred_load()
    rchar_delta = _read_proc_rchar() - rchar0
    stc.close()

    assert len(loaded) == 32
    # Wanted bytes: 16 * (4 KiB + 1 KiB) = 80 KiB. Without bridging 256 KiB gaps (> 16 KiB),
    # total read bytes must stay tiny (< 512 KiB instead of > 4 MiB).
    assert rchar_delta < 512 * 1024, f"stloader bridged ColdPool gaps: rchar_delta={rchar_delta}"
