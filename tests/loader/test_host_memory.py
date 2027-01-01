import sys

import pytest

from exllamav3.util import memory

pytestmark = pytest.mark.nogpu

GiB = 1024 ** 3


def test_cgroup_v2_bounded_with_inactive_file(tmp_path):
    cg_root = tmp_path / "cgroup"
    cg_root.mkdir()
    (cg_root / "memory.max").write_text(f"{16 * GiB}\n")
    (cg_root / "memory.current").write_text(f"{10 * GiB}\n")
    (cg_root / "memory.stat").write_text(f"anon {4 * GiB}\ninactive_file {3 * GiB}\n")
    proc_cg = tmp_path / "self_cgroup"
    proc_cg.write_text("0::/\n")

    avail = memory._cgroup_memory_available(str(proc_cg), str(cg_root))
    assert avail == 9 * GiB


def test_cgroup_v2_bounded_without_stat(tmp_path):
    cg_root = tmp_path / "cgroup"
    cg_root.mkdir()
    (cg_root / "memory.max").write_text(f"{8 * GiB}\n")
    (cg_root / "memory.current").write_text(f"{5 * GiB}\n")
    proc_cg = tmp_path / "self_cgroup"
    proc_cg.write_text("0::/\n")

    avail = memory._cgroup_memory_available(str(proc_cg), str(cg_root))
    assert avail == 3 * GiB


def test_cgroup_v2_unlimited_returns_none(tmp_path):
    cg_root = tmp_path / "cgroup"
    cg_root.mkdir()
    (cg_root / "memory.max").write_text("max\n")
    (cg_root / "memory.current").write_text(f"{2 * GiB}\n")
    proc_cg = tmp_path / "self_cgroup"
    proc_cg.write_text("0::/\n")

    assert memory._cgroup_memory_available(str(proc_cg), str(cg_root)) is None


def test_cgroup_v2_walks_to_ancestor_limit(tmp_path):
    cg_root = tmp_path / "cgroup"
    parent = cg_root / "kubepods"
    leaf = parent / "pod123"
    leaf.mkdir(parents = True)
    (parent / "memory.max").write_text(f"{12 * GiB}\n")
    (parent / "memory.current").write_text(f"{8 * GiB}\n")
    (leaf / "memory.max").write_text("max\n")
    (leaf / "memory.current").write_text(f"{1 * GiB}\n")
    proc_cg = tmp_path / "self_cgroup"
    proc_cg.write_text("0::/kubepods/pod123\n")

    assert memory._cgroup_memory_available(str(proc_cg), str(cg_root)) == 4 * GiB


def test_cgroup_v1_bounded_and_unlimited_sentinel(tmp_path):
    cg_root = tmp_path / "cgroup"
    mem_v1 = cg_root / "memory"
    leaf = mem_v1 / "docker" / "abc"
    leaf.mkdir(parents = True)
    (mem_v1 / "memory.limit_in_bytes").write_text(f"{1 << 62}\n")
    (mem_v1 / "memory.usage_in_bytes").write_text(f"{2 * GiB}\n")
    (leaf / "memory.limit_in_bytes").write_text(f"{10 * GiB}\n")
    (leaf / "memory.usage_in_bytes").write_text(f"{7 * GiB}\n")
    (leaf / "memory.stat").write_text(f"inactive_file {1 * GiB}\ntotal_inactive_file {2 * GiB}\n")
    proc_cg = tmp_path / "self_cgroup"
    proc_cg.write_text("8:memory:/docker/abc\n")

    assert memory._cgroup_memory_available(str(proc_cg), str(cg_root)) == 5 * GiB

    # Flip leaf to kernel "no limit" sentinel -> None
    (leaf / "memory.limit_in_bytes").write_text(f"{(1 << 63) - 4096}\n")
    assert memory._cgroup_memory_available(str(proc_cg), str(cg_root)) is None


def test_host_memory_available_caps_by_cgroup(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    real_open = open

    class _FakeMeminfo:
        def __init__(self, text):
            self._lines = text.splitlines(keepends = True)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            return iter(self._lines)

    def _fake_open(path, *args, **kwargs):
        if path == "/proc/meminfo":
            return _FakeMeminfo(f"MemAvailable:   {64 * 1024 * 1024} kB\n")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", _fake_open)
    monkeypatch.setattr(memory, "_cgroup_memory_available", lambda: 12 * GiB)
    assert memory.host_memory_available() == 12 * GiB

    monkeypatch.setattr(memory, "_cgroup_memory_available", lambda: 128 * GiB)
    assert memory.host_memory_available() == 64 * GiB

    monkeypatch.setattr(memory, "_cgroup_memory_available", lambda: None)
    assert memory.host_memory_available() == 64 * GiB

    # Non-Linux platforms do not consult cgroup limits
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(memory, "_cgroup_memory_available", lambda: 1 * GiB)
    assert memory.host_memory_available() == 64 * GiB


def test_cgroup_missing_files_returns_none(tmp_path):
    assert memory._cgroup_memory_available(str(tmp_path / "nope"), str(tmp_path / "also_nope")) is None
