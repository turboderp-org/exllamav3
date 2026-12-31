import pytest
import torch

from exllamav3.util import memory


@pytest.fixture
def settings(monkeypatch):
    calls = []
    for k in memory._allocator_env:
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setattr(memory, "ROCM", True)
    monkeypatch.setattr(memory.sys, "platform", "linux")
    monkeypatch.setattr(memory, "_expandable_checked", set())
    monkeypatch.setattr(memory, "_expandable_failed", False)
    monkeypatch.setattr(torch._C, "_accelerator_setAllocatorSettings", calls.append, raising = False)
    return calls


def test_on_where_supported(settings, monkeypatch):
    monkeypatch.setattr(memory.torch, "empty", lambda *a, _e = torch.empty, **k: _e(1))
    for device in (0, 1, 0):
        memory.check_expandable_segments(device)
    assert settings == ["expandable_segments:True"] * 2


def test_off_again_where_not(settings, monkeypatch):
    def fail(*a, **k):
        raise RuntimeError("operation not supported")
    monkeypatch.setattr(memory.torch, "empty", fail)
    for device in (0, 1):
        memory.check_expandable_segments(device)
    assert settings == ["expandable_segments:True", "expandable_segments:False"]


@pytest.mark.parametrize("name", memory._allocator_env)
def test_users_choice_stays(settings, monkeypatch, name):
    monkeypatch.setenv(name, "0")
    memory.check_expandable_segments(0)
    assert settings == []
