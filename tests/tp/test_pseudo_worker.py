"""
The output-device rank runs in the main process through PseudoParentConn. Its dispatch has to behave like the child
workers' dispatch loop: run in inference mode (cache state tensors are inference tensors, and the caller can be a thread
outside inference mode, e.g. generator.enqueue() -> disk cache prefetch -> tp_dispatch_all() flushing pending recurrent
rewinds), and hand an exception back as the result, so the child workers' replies to the same command are still
collected and the pipes stay in step. Before, the in-place update raised during the dispatch, the children's replies
stayed unread and the next TP call waited forever.
"""
import threading

import pytest
import torch

from exllamav3.model.model_tp import Model_TPMixin
from exllamav3.model.model_tp_fn import PseudoParentConn


def _pseudo():
    conn = PseudoParentConn.__new__(PseudoParentConn)
    conn.device = 0
    conn.local_context = {}
    conn.result = None
    return conn


def _write_inplace(local_context, t, v):
    t.fill_(v)
    return "ok"


def _noop(local_context):
    return None


def _raise(local_context):
    raise ValueError("rank failed")


class _Child:
    """Child worker pipe stand-in: replies None to every command, in order"""
    def __init__(self):
        self.replies = []

    def send(self, msg):
        self.replies.append(None)

    def poll(self, timeout):
        return bool(self.replies)

    def recv(self):
        return self.replies.pop(0)


def _model(pseudo, children):
    m = Model_TPMixin.__new__(Model_TPMixin)
    m.mp_parent_conn = dict(children)
    m.mp_parent_conn[0] = pseudo
    m.active_devices = list(children) + [0]
    m.tp_output_device = 0
    m.tp_pending_acks = []
    m.tp_pending_refs = None
    m.tp_pending_rewinds = []
    return m


@pytest.mark.nogpu
def test_pseudo_worker_updates_inference_tensors_from_a_plain_thread():
    with torch.inference_mode():
        t = torch.zeros(4)
    conn = _pseudo()
    out = []
    th = threading.Thread(target = lambda: (conn.send((_write_inplace, (t, 3.0))), out.append(conn.recv())))
    th.start()
    th.join()
    assert out == ["ok"]
    assert torch.equal(t, torch.full((4,), 3.0))


@pytest.mark.nogpu
def test_pseudo_worker_returns_exceptions_as_results():
    conn = _pseudo()
    conn.send((_raise, ()))
    r = conn.recv()
    assert isinstance(r, ValueError)


@pytest.mark.nogpu
def test_dispatch_all_keeps_the_child_pipes_in_step_when_the_output_rank_fails():
    children = {1: _Child(), 2: _Child()}
    m = _model(_pseudo(), children)
    with pytest.raises(ValueError, match = "rank failed"):
        m.tp_dispatch_all(_raise, ())
    # Every child reply to the failed command was read: nothing stale is left for the next call
    assert all(not c.replies for c in children.values())
    m.tp_dispatch_all(_noop, ())
    assert all(not c.replies for c in children.values())
