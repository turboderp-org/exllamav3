"""
The tier defers a stash release while the stash's checkpoint write is still queued
(release_after_write) and runs it from _state_written once the writer thread has published
the file. The release the library hands in is RecurrentCache._release_now, which ends in
model.tp_dispatch_all (cache/recurrent.py), so the deferred release puts a second thread on
the tensor-parallel command pipes. The tier rules that out for itself: the ranks' transfers
are dispatched from the main thread "since neither may happen from the writer thread"
(generator/disk_cache.py).

Two threads framing the same pipe pair desynchronises the message framing: the parent
unpickles a frame at the wrong offset and a rank runs a half-command.

No page tier and no device are involved: writing a checkpoint never touches the CPU page
tier, so the tier is given a stand-in that only carries the page layout it reads at startup.
"""

import threading
from types import SimpleNamespace

import pytest
import torch

from exllamav3.cache.recurrent import RecurrentCache, host_pool
from exllamav3.generator.disk_cache import DiskPageCache
from testlib.cache import FakeCacheLayer, phash

pytestmark = pytest.mark.nogpu


@pytest.fixture(autouse = True)
def inference_mode():
    with torch.inference_mode():
        yield


class FakePageTier:
    """Carries the page layout the disk tier reads from its CPU tier at startup and nothing
    else; the checkpoint path under test does not reach into the page tier."""

    def __init__(self, tensors):
        self.tp_groups = []
        self.max_slots = 4
        self.segments = []
        offset = 0
        for t in tensors:
            self.segments.append((t, offset, tuple(t.shape), t.dtype))
            offset += t.numel() * t.element_size()
        self.slab_size = offset

    def __contains__(self, phash):
        return False

    def slab_view(self, slot):
        return None


class RecordingTPModel:
    """Records the thread every tensor-parallel dispatch arrives on, which is where a
    rank's command pipe would be read."""
    loaded_tp = True
    active_devices = [0, 1]

    def __init__(self):
        self.calls = []

    def tp_dispatch_all(self, fn, args):
        self.calls.append((getattr(fn, "__name__", str(fn)), threading.current_thread().name))


class FakeRecurrentCache:
    """Carries only the two release methods, and those are the real ones."""
    _release_tp = RecurrentCache._release_tp
    _release_now = RecurrentCache._release_now

    def __init__(self, model):
        self.model = model


def build_disk(tmp_path):
    k = torch.zeros((32, 4, 8), dtype = torch.half)
    cache = SimpleNamespace(layers = {0: FakeCacheLayer([k])})
    return DiskPageCache(str(tmp_path), [cache], FakePageTier([k]), 1 << 30,
                         fingerprint = "release-thread", min_state_distance = 0)


def stash(**extra):
    # A checkpoint stash lives in host RAM, like every real stash does
    stashed = {"position": 32, "checkpoint_size": 1 << 16,
               "target": {"conv": torch.randn((4, 32, 4, 8)).half()}}
    stashed.update(extra)
    return stashed


def test_deferred_stash_release_does_not_run_on_the_writer_thread(tmp_path):
    """Whatever release_after_write defers has to come back on the calling thread."""
    disk = build_disk(tmp_path)
    where = []

    stashed = stash()
    assert disk.write_state(phash(1), stashed, force = True)
    disk.release_after_write(stashed, lambda s: where.append(threading.current_thread().name))
    assert where == []                       # still queued, so still deferred

    disk.flush()                             # writer thread publishes
    assert where == [], "the writer thread ran the release itself"

    disk.drain_deferred_releases()           # the main thread runs it
    disk.close()

    assert where == [threading.main_thread().name], \
        f"deferred stash release ran on {where}"


def test_deferred_stash_release_does_not_dispatch_on_the_writer_thread(tmp_path):
    """The production release is RecurrentCache._release_now; for a cache under tensor
    parallelism it dispatches on the command pipes, so deferring it into the writer thread
    dispatches there."""
    disk = build_disk(tmp_path)
    model = RecordingTPModel()
    cache = FakeRecurrentCache(model)

    stashed = stash(tp_handle = 7)
    assert disk.write_state(phash(1), stashed, force = True)
    disk.release_after_write(stashed, cache._release_now)
    assert model.calls == []

    disk.flush()                             # writer thread publishes
    assert model.calls == [], "the writer thread dispatched on the tensor-parallel pipes"

    disk.drain_deferred_releases()           # the main thread runs the release
    disk.close()

    assert [name for name, _ in model.calls] == ["mp_cache_recurrent_del"], model.calls
    off_main = [thread for _, thread in model.calls if thread != threading.main_thread().name]
    assert not off_main, \
        f"tensor-parallel dispatch from {off_main}: the command pipes belong to the main thread"


def test_deferred_release_still_returns_the_stash_buffers(tmp_path):
    """Parking the release must not drop it: the buffers go back to the pool as before"""
    disk = build_disk(tmp_path)
    cache = FakeRecurrentCache(RecordingTPModel())
    conv = torch.randn((4, 32, 4, 9)).half()   # a shape no other test in the pool has seen

    stashed = {"position": 32, "checkpoint_size": 1 << 16, "target": {"conv": conv}}
    assert disk.write_state(phash(1), stashed, force = True)
    disk.release_after_write(stashed, cache._release_now)
    disk.flush()
    disk.drain_deferred_releases()
    disk.close()

    assert host_pool.take(conv.shape, conv.dtype) is conv


def test_checkpoint_still_round_trips(tmp_path):
    """The write path itself is unchanged: what was stashed comes back bit-exact"""
    disk = build_disk(tmp_path)
    conv = torch.randn((4, 32, 4, 10)).half()

    stashed = {"position": 32, "checkpoint_size": 1 << 16, "target": {"conv": conv}}
    assert disk.write_state(phash(1), stashed, force = True)
    disk.flush()
    restored = disk.read_state(phash(1))
    disk.close()

    assert restored is not None
    assert torch.equal(restored["target"]["conv"], conv)
