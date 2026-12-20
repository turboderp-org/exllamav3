"""Layer-split loops keep the current CUDA device on each module's device and restore it on exit."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from exllamav3.model.model_ls import Model_LSMixin, _LSDeviceContext


class _RecordingModule:
    def __init__(self, device, index, calls, fail_at):
        self.device = device
        self.index = index
        self.calls = calls
        self.fail_at = fail_at
        self.caps = {}

    def prepare_for_device(self, x, params):
        if self.device is not None and self.device.type == "cuda":
            assert torch.cuda.current_device() == self.device.index
        return x

    def forward(self, x, params):
        if self.device is not None and self.device.type == "cuda":
            assert torch.cuda.current_device() == self.device.index
        self.calls.append(self.index)
        if self.index == self.fail_at:
            raise RuntimeError("injected module failure")
        return x


class _StubLSModel(Model_LSMixin):
    def __init__(self, fwd_modules, last_kv_module_idx_instance):
        self.config = SimpleNamespace(moe_cpu_hosts = {})
        self.fwd_modules = fwd_modules
        self.last_kv_module_idx_instance = last_kv_module_idx_instance

    def get_layer_instances(self):
        return []


@pytest.mark.nogpu
def test_ls_device_context_transitions_and_no_cuda0_init():
    """Only exchanges on GPU transitions and passes prev == -1 back to _maybe_exchange_device
    so an idle cuda:0 is never initialized on restore (e.g. -gs 0,24,24)."""
    exchanges = []
    restores = []

    def fake_exchange(idx):
        prev = -1 if not exchanges else exchanges[-1]
        exchanges.append(idx)
        return prev

    def fake_maybe_exchange(idx):
        restores.append(idx)
        return -1

    with patch.object(torch.cuda, "_exchange_device", side_effect = fake_exchange), \
         patch.object(torch.cuda, "_maybe_exchange_device", side_effect = fake_maybe_exchange):
        ctx = _LSDeviceContext()
        ctx.enter(None)
        ctx.enter(torch.device("cpu"))
        ctx.enter(torch.device("cuda:1"))
        ctx.enter(torch.device("cuda:1"))
        ctx.enter(torch.device("cpu"))
        ctx.enter(torch.device("cuda:2"))
        ctx.enter(torch.device("cuda:2"))
        ctx.restore()
        ctx.restore()  # idempotent

    assert exchanges == [1, 2]
    assert restores == [-1]


@pytest.mark.cuda_only
@pytest.mark.multi_gpu(n = 2)
@pytest.mark.parametrize("method", ["forward_ls", "prefill_ls"])
@pytest.mark.parametrize("fail_at", [None, 0, 4])
@pytest.mark.parametrize("side", [0, 1])
def test_loop_selects_and_restores_device(devices, method, fail_at, side):
    calls = []
    sequence = [devices[1], devices[1], torch.device("cpu"), None, devices[0]]
    modules = [_RecordingModule(d, i, calls, fail_at) for i, d in enumerate(sequence)]
    fwd_modules = [(m, 0, i) for i, m in enumerate(modules)]
    if method == "prefill_ls":
        sentinel = _RecordingModule(devices[1], 5, calls, 5)
        fwd_modules.append((sentinel, 0, 5))
    model = _StubLSModel(fwd_modules, last_kv_module_idx_instance = (4, 0))
    invoke = getattr(model, method)
    x = torch.empty(1)
    params = {}
    with torch.cuda.device(devices[side]):
        if fail_at is None:
            result = invoke(x, params)
            assert result is (None if method == "prefill_ls" else x)
            assert calls == list(range(5))
        else:
            with pytest.raises(RuntimeError, match = "injected module failure"):
                invoke(x, params)
            assert calls == list(range(fail_at + 1))
        assert torch.cuda.current_device() == devices[side].index


@pytest.mark.cuda_only
@pytest.mark.multi_gpu(n = 2)
@torch.inference_mode()
def test_sdpa_prefill_paged_kv_update_guards_foreign_device(devices):
    """paged_attn_triton_prefill's SDPA fast path must append KV on q.device even when
    another CUDA device is currently active."""
    from exllamav3.modules.attention_fn import triton_paged

    d0, d1 = devices[0], devices[1]
    bsz, q_len, n_qh, n_kvh, hd, page_size = 1, 64, 4, 2, 64, 256
    torch.manual_seed(0)
    q = torch.randn((bsz, q_len, n_qh, hd), dtype = torch.half, device = d1)
    k = torch.randn((bsz, q_len, n_kvh, hd), dtype = torch.half, device = d1)
    v = torch.randn((bsz, q_len, n_kvh, hd), dtype = torch.half, device = d1)
    k_cache = torch.zeros((2, page_size, n_kvh, hd), dtype = torch.half, device = d1)
    v_cache = torch.zeros((2, page_size, n_kvh, hd), dtype = torch.half, device = d1)
    bt = torch.tensor([[0, 1]], dtype = torch.int32, device = d1)
    seqlens = torch.tensor([0], dtype = torch.int32, device = d1)

    with patch.object(triton_paged, "_window_prefill_ok", return_value = True):
        with torch.cuda.device(d0):
            out = triton_paged.paged_attn_triton_prefill(
                q, k, v, k_cache, v_cache, bt, seqlens, causal = True,
            )
            assert torch.cuda.current_device() == d0.index

    torch.cuda.synchronize(d1)
    assert torch.equal(k_cache[0, :q_len], k[0])
    assert torch.equal(v_cache[0, :q_len], v[0])
    assert torch.isfinite(out).all()
