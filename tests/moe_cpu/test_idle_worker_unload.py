"""
CPU MoE idle worker lifecycle in Model.load_gen(), Model.load(), and Model.unload() (issue #639).
Components without offloaded MoE layers must not leak a pre-spawned worker or stale moe_cpu_hosts
entry, and unloading one component must never touch another component's active worker. No GPU needed.
"""

from types import SimpleNamespace

import pytest
import torch

import exllamav3.model.model as model_mod
import exllamav3.model.moe_cpu_host as mch
from exllamav3.model.model import Model
from exllamav3.modules.block_sparse_mlp_cpu import BlockSparseMLP_CPU

pytestmark = pytest.mark.nogpu


class FakeModule:
    def __init__(self, key = "m.0", children = (), fail_exc = None):
        self.key, self.modules, self.fail_exc = key, list(children), fail_exc
        self.caps, self.device = {}, None
    def __iter__(self):
        yield self
        for m in self.modules: yield from m
    def can_defer_load(self): return False
    def load(self, device, **kwargs):
        if self.fail_exc is not None: raise self.fail_exc
        self.device = device
        for m in self.modules: m.load(device, **kwargs)
    def unload(self):
        for m in self.modules: m.unload()
        self.device = None


class FakeMoeModule(FakeModule, BlockSparseMLP_CPU):
    def __init__(self, key = "moe.0", register_on_load = False, fail_exc = None, on_load = None):
        super().__init__(key = key, fail_exc = fail_exc)
        self.register_on_load, self.on_load, self.host = register_on_load, on_load, None
    def load(self, device, **kwargs):
        if self.on_load is not None: self.on_load(self)
        super().load(device, **kwargs)
        if self.register_on_load:
            self.host = mch.MoeCpuHost.for_config(self.config)
            self.host._spawn()
            self.host.live_layers += 1
    def unload(self):
        if self.host is not None:
            self.host.unregister()
            self.host = None
        super().unload()


class FakeHost:
    def __init__(self, component = "text", live_layers = 0, shutdown_exc = None):
        self.component, self.live_layers, self.shutdown_exc = component, live_layers, shutdown_exc
        self.spawn_calls = self.ensure_started_calls = self.shutdown_calls = 0
        self.alive = False
    def _spawn(self): self.spawn_calls += 1; self.alive = True
    def commit_module(self, module_key): pass
    def ensure_started(self): self.ensure_started_calls += 1
    def unregister(self):
        if self.live_layers:
            self.live_layers -= 1
            if self.live_layers == 0: self.shutdown()
    def shutdown(self):
        self.shutdown_calls += 1
        self.alive, self.live_layers = False, 0
        if self.shutdown_exc is not None: raise self.shutdown_exc


def _make_config(**infer_kw):
    params = dict(moe_cpu_component = "text", moe_cpu_offload = 0, moe_cpu_split = 0,
                  draft_moe_cpu_offload = 0, draft_moe_cpu_split = 0, vision_pinned = False) | infer_kw
    return SimpleNamespace(
        directory = "/tmp/fake-model", architecture = "FakeArch", layer_map = None,
        stc = SimpleNamespace(release_arena = lambda: None), infer_params = SimpleNamespace(**params),
    )


def _make_model(config, modules, component = "text"):
    model = object.__new__(Model)
    model.__dict__.update(
        config = config, modules = list(modules), fwd_modules = [], caps = {"supports_tp": True},
        active_devices = [], output_device = None, cache_weakrefs = {},
        pipeline = None, loaded_tp = False, tp_backend = None,
    )
    if component is not None: model.component = component
    for m in model: m.config = config
    return model


def _patch_load_env(monkeypatch):
    created = []
    monkeypatch.setattr(model_mod, "free_mem", lambda: None)
    monkeypatch.setattr(model_mod.g_tensor_cache, "drop_all", lambda: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    def fake_for_config(cls, config):
        comp = getattr(config.infer_params, "moe_cpu_component", "text")
        hosts = config.__dict__.setdefault("moe_cpu_hosts", {})
        if comp not in hosts:
            hosts[comp] = FakeHost(component = comp)
            created.append(hosts[comp])
        return hosts[comp]
    monkeypatch.setattr(mch.MoeCpuHost, "for_config", classmethod(fake_for_config))
    return created


def test_unload_real_moe_cpu_host_shuts_down_and_unregisters_atexit(monkeypatch):
    events = {"sent": [], "joined": 0}
    conn = lambda: SimpleNamespace(send = events["sent"].append, poll = lambda timeout = 0: False, close = lambda: None)
    class FakeProcess:
        def __init__(self, target, args, daemon): self.alive = False
        def start(self): self.alive = True
        def is_alive(self): return self.alive
        def join(self, timeout = None): events["joined"] += 1; self.alive = False
        terminate = kill = lambda self: setattr(self, "alive", False)

    ctx = SimpleNamespace(Process = FakeProcess, Pipe = lambda duplex: (conn(), conn()))
    monkeypatch.setattr(mch.multiprocessing, "get_context", lambda method: ctx)
    config = _make_config(moe_cpu_component = "vision")
    host = mch.MoeCpuHost.for_config(config)
    host._spawn()
    try:
        assert host.proc is not None and host.shutdown in mch.cleanupper.atexit_fns
        _make_model(config, [FakeModule("vision.0")], component = "vision").unload()
        assert host.proc is None and host.conn is None and host.shutdown not in mch.cleanupper.atexit_fns
        assert ("quit",) in events["sent"] and events["joined"] == 1 and "vision" not in config.moe_cpu_hosts
    finally:
        host.shutdown()


def test_unload_component_isolation_defaults_and_error_safety():
    config = _make_config()
    text_host, vision_host = FakeHost("text", live_layers = 2), FakeHost("vision", live_layers = 0)
    for h in (text_host, vision_host): h._spawn()
    config.moe_cpu_hosts = {"text": text_host, "vision": vision_host}

    m0, m1 = FakeMoeModule("text.0"), FakeMoeModule("text.1")
    m0.host = m1.host = text_host
    text = _make_model(config, [m0, m1], component = "text")
    vision = _make_model(config, [FakeModule("vision.0")], component = "vision")

    # Unloading vision shuts down only vision even if infer_params points at text; double unload is safe
    config.infer_params.moe_cpu_component = "text"
    vision.unload(); vision.unload()
    assert vision_host.shutdown_calls == 1 and not vision_host.alive
    assert text_host.shutdown_calls == 0 and text_host.alive and config.moe_cpu_hosts == {"text": text_host}

    # Unloading text shuts down text even if infer_params points at vision
    config.infer_params.moe_cpu_component = "vision"
    text.unload()
    assert not text_host.alive and text_host.live_layers == 0 and config.moe_cpu_hosts == {}

    # Model without .component defaults cleanly to "text"; hosts.pop runs even when shutdown raises
    broken = FakeHost("text", live_layers = 0, shutdown_exc = RuntimeError("pipe dead"))
    broken._spawn()
    config.moe_cpu_hosts = {"text": broken}
    default_model = _make_model(config, [FakeModule("m.0")], component = None)
    assert not hasattr(default_model, "component")
    with pytest.raises(RuntimeError, match = "pipe dead"): default_model.unload()
    assert broken.shutdown_calls == 1 and config.moe_cpu_hosts == {}

    # Safe when config has no moe_cpu_hosts attribute or an empty dict
    _make_model(_make_config(), [FakeModule("m.0")]).unload()
    default_model.unload()


@pytest.mark.parametrize("component, is_moe, infer_kw, load_kw, expected_exc", [
    ("vision", False, {"draft_moe_cpu_offload": 2}, {"device": "cuda:0"}, None),
    ("vision", False, {"draft_moe_cpu_split": 4}, {"device": "cuda:0"}, None),
    ("text", False, {"moe_cpu_offload": 2}, {"device": "cuda:0"}, None),
    ("text", False, {"moe_cpu_split": 4}, {"device": "cuda:0"}, None),
    ("text", True, {"moe_cpu_offload": 2}, {"device": "cpu"}, None),
    ("text", True, {"moe_cpu_offload": 2}, {"device": torch.device("cpu")}, None),
    ("text", True, {"moe_cpu_offload": 2}, {"tensor_p": True}, NotImplementedError),
    ("text", True, {"moe_cpu_offload": 2}, {"device": "cuda:0", "reserve_per_device": 1.0}, AssertionError),
    ("text", True, {"moe_cpu_offload": 2}, {"device": "cuda:0", "max_chunk_size": 0}, AssertionError),
], ids = ["vision_offload", "vision_split", "dense_offload", "dense_split",
          "cpu_str", "cpu_device", "tensor_p", "bad_single_dev_args", "bad_chunk_arg"])
def test_load_gen_skips_prespawn_when_ineligible_or_invalid(monkeypatch, component, is_moe, infer_kw, load_kw, expected_exc):
    created = _patch_load_env(monkeypatch)
    config = _make_config(**infer_kw)
    model = _make_model(config, [FakeMoeModule("m.0") if is_moe else FakeModule("m.0")], component = component)
    if expected_exc is not None:
        with pytest.raises(expected_exc): list(model.load_gen(generator = False, **load_kw))
    else:
        list(model.load_gen(generator = False, **load_kw))
    assert created == [] and not getattr(config, "moe_cpu_hosts", None)


@pytest.mark.parametrize("device", ["cuda:0", torch.device("cuda:0")], ids = ["str_cuda", "torch_cuda"])
def test_load_prespawns_nested_moe_and_distinguishes_idle_vs_active(monkeypatch, device):
    created, saw_prespawn = _patch_load_env(monkeypatch), []
    config = _make_config(moe_cpu_offload = 2)

    # Nested MoE module that does not offload: pre-spawns, shuts down & pops before ensure_started()
    probe = lambda m: saw_prespawn.append("text" in getattr(m.config, "moe_cpu_hosts", {}) and m.config.moe_cpu_hosts["text"].alive)
    _make_model(config, [FakeModule("b.0", [FakeMoeModule("b.0.mlp", on_load = probe)])]).load(device = device)
    assert saw_prespawn == [True] and len(created) == 1 and created[0].spawn_calls == 1
    assert created[0].shutdown_calls == 1 and created[0].ensure_started_calls == 0
    assert not created[0].alive and config.moe_cpu_hosts == {}

    # Active MoE module that offloads: stays alive, Model.load() calls ensure_started(), unload() shuts it down
    active = _make_model(config, [FakeMoeModule("moe.0", register_on_load = True)])
    active.load(device = device)
    assert len(created) == 2 and created[1].alive and created[1].live_layers == 1
    assert created[1].ensure_started_calls == 1 and created[1].shutdown_calls == 0 and config.moe_cpu_hosts == {"text": created[1]}
    active.unload()
    assert not created[1].alive and config.moe_cpu_hosts == {}


def test_load_gen_abort_and_partial_failure_cleanup(monkeypatch):
    created, config = _patch_load_env(monkeypatch), _make_config(moe_cpu_offload = 2)

    # Failure before any layer registers shuts down and pops the idle host
    failing = _make_model(config, [FakeMoeModule("moe.0", fail_exc = ValueError("corrupt"))])
    with pytest.raises(ValueError, match = "corrupt"): list(failing.load_gen(device = "cuda:0", generator = False))
    assert len(created) == 1 and created[0].shutdown_calls == 1 and config.moe_cpu_hosts == {}

    # Early generator close shuts down and pops the idle host
    early = _make_model(config, [FakeMoeModule("moe.0")])
    monkeypatch.setattr(early, "_load_autosplit", lambda *a, **kw: iter(((0, 1), (1, 1))))
    gen = early.load_gen(generator = True)
    assert next(gen) == (0, 1) and created[1].alive
    gen.close()
    assert created[1].shutdown_calls == 1 and not created[1].alive and config.moe_cpu_hosts == {}

    # Failure AFTER a layer registered keeps the host alive until caller calls model.unload()
    partial = _make_model(config, [FakeMoeModule("m.0", register_on_load = True), FakeMoeModule("m.1", fail_exc = ValueError("layer 1"))])
    with pytest.raises(ValueError, match = "layer 1"): list(partial.load_gen(device = "cuda:0", generator = False))
    assert len(created) == 3 and created[2].alive and created[2].live_layers == 1
    partial.unload()
    assert not created[2].alive and created[2].live_layers == 0 and config.moe_cpu_hosts == {}
