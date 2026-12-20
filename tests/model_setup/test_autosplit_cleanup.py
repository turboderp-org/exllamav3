"""
Regression tests for Model_LSMixin._load_autosplit() cleanup on success, failure, and early close.

When autosplit loading raises (OOM or non-OOM exception) or the load_gen() generator is closed
early, it must abort any open deferred load, release per-process CUDA memory fractions on touched
devices, free any temporary recurrent states acquired from attached caches, and close config.stc.
Normal completion must keep the same cleanup without calling abort_deferred_load().
"""

from types import SimpleNamespace
import weakref

import pytest
import torch

import exllamav3.model.model_ls as model_ls
from exllamav3.model.model_ls import Model_LSMixin

pytestmark = pytest.mark.nogpu


class FakeStc:
    def __init__(self):
        self.aborted = 0
        self.closed = 0

    def begin_deferred_load(self, arena = True):
        pass

    def end_deferred_load(self):
        pass

    def commit_deferred_load(self):
        pass

    def release_arena(self, device = None):
        pass

    def abort_deferred_load(self):
        self.aborted += 1

    def close(self):
        self.closed += 1


class FakeRecurrentState:
    def __init__(self, cache, slot):
        self.cache = cache
        self.slot = slot
        self.position = 0
        self.freed = 0

    def reset(self):
        self.position = 0

    def free(self):
        self.freed += 1
        self.cache.release_state(self)


class FakeCache:
    def __init__(self):
        self.free_list = [0]

    def get_new_state(self):
        assert self.free_list, "Cannot create new state: no available slots"
        return FakeRecurrentState(self, self.free_list.pop(0))

    def release_state(self, state):
        self.free_list.append(state.slot)


class FakeModule:
    def __init__(self, key, caps = None, fail_exc = None, cache_layers = ()):
        self.key = key
        self.caps = caps or {}
        self.fail_exc = fail_exc
        self.cache_layers = list(cache_layers)
        self.modules = []
        self.device = None

    def __iter__(self):
        yield self

    def can_defer_load(self):
        return False

    def load(self, device, max_chunk_size = None):
        if self.fail_exc is not None:
            raise self.fail_exc
        self.device = device

    def unload(self):
        self.device = None


class StubModel(Model_LSMixin):
    def __init__(self, modules):
        super().__init__()
        self.modules = modules
        self.caps = {"autosplit_load_fwd": False}
        self.active_devices = []

    def __iter__(self):
        for m in self.modules:
            yield from m

    def get_layer_instances(self, layer_idx):
        return (0,)


def _patch_memory_hooks(monkeypatch):
    unset_calls = []
    monkeypatch.setattr(model_ls, "set_memory_fraction_use", lambda use, dev: use)
    monkeypatch.setattr(model_ls, "set_memory_fraction_reserve", lambda res, dev: res)
    monkeypatch.setattr(model_ls, "unset_memory_fraction", lambda devs: unset_calls.append(list(devs)))
    monkeypatch.setattr(model_ls, "free_mem", lambda: None)
    monkeypatch.setattr(model_ls, "prepare_for_attn", lambda x, p: None)
    return unset_calls


def _make_setup(modules):
    cache = FakeCache()
    cache_ref = weakref.ref(cache)
    cache_weakrefs = {1: cache_ref}
    modules[0].caps["kv_cache"] = True
    modules[0].caps["recurrent_cache"] = True
    modules[0].cache_layers = [SimpleNamespace(cache_id = 1)]
    stc = FakeStc()
    config = SimpleNamespace(
        stc = stc,
        infer_params = SimpleNamespace(vision_pinned = False),
    )
    model = StubModel(modules)
    return model, config, cache, cache_weakrefs, stc


def _run_autosplit(model, config, cache_weakrefs, generator = False, attached_modules = None):
    return model._load_autosplit(
        progressbar = False,
        reserve_per_device = None,
        use_per_device = [1 << 30],
        active_devices = [0],
        max_chunk_size = 16,
        max_output_size = 16,
        max_output_factor = 1,
        callback_sync = None,
        generator = generator,
        config = config,
        modules = model.modules,
        verbose = False,
        max_batch_size = 1,
        cache_weakrefs = cache_weakrefs,
        autosplit_no_forward = True,
        attached_modules = attached_modules,
    )


@pytest.mark.parametrize("generator", [False, True])
def test_autosplit_success_cleans_up_without_aborting(monkeypatch, generator):
    unset_calls = _patch_memory_hooks(monkeypatch)
    real_zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda shape, dtype = None, device = None: real_zeros(shape, dtype = dtype))

    m0 = FakeModule("layer.0")
    m1 = FakeModule("layer.1")
    model, config, cache, cache_weakrefs, stc = _make_setup([m0, m1])

    yielded = list(_run_autosplit(model, config, cache_weakrefs, generator = generator))

    assert yielded == ([(0, 2), (1, 2), (2, 2)] if generator else [])
    assert unset_calls == [[0]]
    assert cache.free_list == [0]
    assert stc.aborted == 0
    assert stc.closed == 1
    assert model.active_devices == [0]


def test_autosplit_oom_cleans_up_fraction_recurrent_state_and_stc(monkeypatch):
    unset_calls = _patch_memory_hooks(monkeypatch)
    real_zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda shape, dtype = None, device = None: real_zeros(shape, dtype = dtype))

    m0 = FakeModule("layer.0")
    m1 = FakeModule("layer.1", fail_exc = RuntimeError("CUDA out of memory"))
    model, config, cache, cache_weakrefs, stc = _make_setup([m0, m1])

    with pytest.raises(RuntimeError, match = "Insufficient VRAM in split for model and cache"):
        for _ in _run_autosplit(model, config, cache_weakrefs):
            pass

    assert unset_calls == [[0]]
    assert cache.free_list == [0]
    assert stc.aborted >= 1
    assert stc.closed == 1
    assert model.active_devices == []


def test_autosplit_non_oom_error_cleans_up(monkeypatch):
    unset_calls = _patch_memory_hooks(monkeypatch)
    real_zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda shape, dtype = None, device = None: real_zeros(shape, dtype = dtype))

    m0 = FakeModule("layer.0", fail_exc = ValueError("corrupt weight"))
    model, config, cache, cache_weakrefs, stc = _make_setup([m0])

    with pytest.raises(ValueError, match = "corrupt weight"):
        for _ in _run_autosplit(model, config, cache_weakrefs):
            pass

    assert unset_calls == [[0]]
    assert cache.free_list == [0]
    assert stc.aborted >= 1
    assert stc.closed == 1
    assert model.active_devices == []


def test_autosplit_early_generator_close_cleans_up(monkeypatch):
    unset_calls = _patch_memory_hooks(monkeypatch)
    real_zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda shape, dtype = None, device = None: real_zeros(shape, dtype = dtype))

    m0 = FakeModule("layer.0")
    m1 = FakeModule("layer.1")
    model, config, cache, cache_weakrefs, stc = _make_setup([m0, m1])

    gen = _run_autosplit(model, config, cache_weakrefs, generator = True)
    assert next(gen) == (0, 2)
    assert next(gen) == (1, 2)
    gen.close()

    assert unset_calls == [[0]]
    assert cache.free_list == [0]
    assert stc.aborted == 1
    assert stc.closed == 1
    assert model.active_devices == []


def test_autosplit_attached_non_oom_error_aborts_and_closes_attached_stc(monkeypatch):
    unset_calls = _patch_memory_hooks(monkeypatch)
    real_zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda shape, dtype = None, device = None: real_zeros(shape, dtype = dtype))

    m0 = FakeModule("layer.0")
    model, config, cache, cache_weakrefs, stc = _make_setup([m0])

    draft_stc = FakeStc()
    draft_mod = FakeModule("draft.0", fail_exc = ValueError("corrupt draft weight"))
    draft_mod.config = SimpleNamespace(stc = draft_stc)
    draft_mod.can_defer_load = lambda: True

    with pytest.raises(ValueError, match = "corrupt draft weight"):
        for _ in _run_autosplit(model, config, cache_weakrefs, attached_modules = {0: [draft_mod]}):
            pass

    assert unset_calls == [[0]]
    assert cache.free_list == [0]
    assert stc.aborted >= 1
    assert stc.closed == 1
    assert draft_stc.aborted == 1
    assert draft_stc.closed == 1
    assert model.active_devices == []


def test_autosplit_attached_success_closes_attached_stc_without_aborting(monkeypatch):
    unset_calls = _patch_memory_hooks(monkeypatch)
    real_zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda shape, dtype = None, device = None: real_zeros(shape, dtype = dtype))

    m0 = FakeModule("layer.0")
    model, config, cache, cache_weakrefs, stc = _make_setup([m0])

    draft_stc = FakeStc()
    draft_mod = FakeModule("draft.0")
    draft_mod.config = SimpleNamespace(stc = draft_stc)
    draft_mod.can_defer_load = lambda: True

    list(_run_autosplit(model, config, cache_weakrefs, attached_modules = {0: [draft_mod]}))

    assert unset_calls == [[0]]
    assert cache.free_list == [0]
    assert stc.aborted == 0
    assert stc.closed == 1
    assert draft_stc.aborted == 0
    assert draft_stc.closed == 1
    assert model.active_devices == [0]
