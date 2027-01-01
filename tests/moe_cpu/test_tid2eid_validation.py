"""CPU-only tests verifying gate.tid2eid expert-index bounds on both GPU/split and CPU-MoE offload load paths."""

from types import SimpleNamespace

import pytest
import torch

from exllamav3.modules.block_sparse_mlp import BlockSparseMLP

pytestmark = pytest.mark.nogpu


class _ReachedRouting(Exception):
    pass


class _StubSTC:
    def __init__(self, tid2eid: torch.Tensor):
        self._tid2eid = tid2eid
        self.tensor_file_map = {}

    def get_tensor(self, key, device, optional = False, allow_bf16 = False, no_defer = False):
        if key.endswith(".mul1"):
            return torch.empty(1, dtype = torch.int16)
        if key.endswith(".gate.tid2eid"):
            assert no_defer is True
            return self._tid2eid
        return None

    def list_tensors(self, key):
        # trellis_rate(32) == 2 (tile_width = 16 * K) is supported by load_cpu_offload's header probe
        return {f"{key}.trellis": {"shape": [1, 1, 32]}}


class _Expert:
    def __init__(self, key: str):
        self.key = key


def _make_module(tid2eid: torch.Tensor, num_experts: int = 8):
    m = BlockSparseMLP.__new__(BlockSparseMLP)
    m.key = "model.layers.0.mlp"
    m.num_experts = num_experts
    m.tid2eid_key = "gate.tid2eid"
    m.tid2eid = None
    m.e_score_correction_bias_key = None
    m.e_score_bias_vl_key = None
    m.per_expert_scale_key = None
    m.gated = False
    m.gates = []
    m.ups = [_Expert(f"{m.key}.up_proj")]
    m.downs = [_Expert(f"{m.key}.down_proj")]
    m.modules = []
    m.cpu_split_first = None
    m.config = SimpleNamespace(stc = _StubSTC(tid2eid))
    m.cpu_maybe_offload_load = lambda device, **kwargs: False
    m.cpu_maybe_split_load = lambda device, **kwargs: None
    return m


@pytest.mark.parametrize("loader", ["load", "load_cpu_offload"])
@pytest.mark.parametrize(
    "values, dtype",
    [
        ([-1, 0], torch.int32),
        ([0, 8], torch.int32),
        ([0, 2147483647], torch.int32),
        ([0, 2**32], torch.int64),
    ],
)
def test_tid2eid_out_of_range_rejected_before_routing(loader, values, dtype):
    m = _make_module(torch.tensor(values, dtype = dtype), num_experts = 8)
    routing_called = []

    def fail_if_reached(**kwargs):
        routing_called.append(True)
        raise _ReachedRouting

    m.load_routing = fail_if_reached
    with pytest.raises(ValueError, match = r"outside the 8 routed experts"):
        getattr(m, loader)(torch.device("cpu"))
    assert routing_called == []
    assert m.tid2eid is None


@pytest.mark.parametrize("loader", ["load", "load_cpu_offload"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
def test_tid2eid_non_integer_dtype_rejected(loader, dtype):
    m = _make_module(torch.zeros(2, dtype = dtype), num_experts = 8)
    m.load_routing = lambda **kwargs: (_ for _ in ()).throw(_ReachedRouting())
    with pytest.raises(ValueError, match = r"expected integer dtype"):
        getattr(m, loader)(torch.device("cpu"))
    assert m.tid2eid is None


@pytest.mark.parametrize("loader", ["load", "load_cpu_offload"])
@pytest.mark.parametrize("values, dtype", [([], torch.int32), ([0, 3, 7], torch.int32), ([0, 3, 7], torch.int64)])
def test_tid2eid_valid_and_empty_accepted(loader, values, dtype):
    tid2eid = torch.tensor(values, dtype = dtype)
    m = _make_module(tid2eid, num_experts = 8)
    if loader == "load_cpu_offload":
        def stop_at_routing(**kwargs):
            raise _ReachedRouting

        m.load_routing = stop_at_routing
        with pytest.raises(_ReachedRouting):
            m.load_cpu_offload(torch.device("cpu"))
    else:
        m.load(torch.device("cpu"))
    assert torch.equal(m.tid2eid, tid2eid)


@pytest.mark.parametrize("loader", ["load", "load_cpu_offload"])
def test_tid2eid_skipped_when_key_unset(loader):
    m = _make_module(torch.tensor([-1], dtype = torch.int32), num_experts = 8)
    m.tid2eid_key = None
    if loader == "load_cpu_offload":
        def stop_at_routing(**kwargs):
            raise _ReachedRouting

        m.load_routing = stop_at_routing
        with pytest.raises(_ReachedRouting):
            m.load_cpu_offload(torch.device("cpu"))
    else:
        m.load(torch.device("cpu"))
    assert m.tid2eid is None
