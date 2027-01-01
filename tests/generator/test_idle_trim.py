import threading

import pytest

from exllamav3.util import memory

pytestmark = pytest.mark.nogpu


def test_trim_waits_for_idle(monkeypatch):
    trimmed = threading.Event()
    monkeypatch.setattr(memory, "malloc_trim", trimmed.set)
    memory.malloc_trim_later(0.2)
    memory.cancel_malloc_trim()
    assert not trimmed.wait(0.4)
    memory.malloc_trim_later(0.05)
    assert trimmed.wait(5)
    memory.cancel_malloc_trim()
