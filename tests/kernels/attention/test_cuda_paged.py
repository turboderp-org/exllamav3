"""
The CUDA kernels for attention over a quantized K/V cache (modules/attention_fn/cuda_paged.py) against the same attention computed
in fp64 from the unpacked cache. Decode runs through a whole Attention module with synthetic EXL3 weights, prefill through
paged_attn_triton_prefill, which hands over to the kernels.
"""
import pytest
import torch

import exllamav3.modules.attn as attn_mod
from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.attention_fn import cuda_paged, triton_paged
from testlib import exl3
from testlib.checkpoint import module_config
from testlib.graph import _rfn
from testlib.parity import mutated
from testlib.quant_attention import exact_attention, random_chunk

pytestmark = pytest.mark.cuda_only
MAX_TOKENS = 32768
LIMIT = 2.5e-3   # relative error of the output: q, K, V, the weights and the output are all rounded to fp16
SHAPES = pytest.mark.parametrize("head_dim, n_kv, group, bits", [
    (256, 4, 6, (6, 5)), (256, 4, 6, (8, 8)), (256, 2, 8, (4, 4)), (256, 2, 8, (7, 3)),
    (128, 8, 4, (6, 5)), (128, 8, 4, (5, 2)), (128, 2, 16, (8, 8)), (128, 2, 16, (4, 4)),
])


@pytest.fixture(autouse = True)
def kernels(device, monkeypatch):
    """The kernels on, on any architecture they can be built for, and compiled anew"""
    monkeypatch.setattr(cuda_paged, "CUDA_PAGED_QUANT", 2)
    monkeypatch.setattr(cuda_paged, "_kernels", {})
    monkeypatch.setattr(cuda_paged, "_failed", False)
    build = cuda_paged.compile_image

    def without_calls(*args):
        """A system call, even one never made, has the driver set aside a stack of gigabytes outside torch's sight"""
        image = build(*args)
        assert b"__cuda_syscall" not in image
        return image
    monkeypatch.setattr(cuda_paged, "compile_image", without_calls)
    if not cuda_paged.serves(device, 256, 8, 8):
        pytest.skip("needs sm_90 or later")


def make_attn(tmp_path, device, head_dim, n_kv, group, bits):
    from exllamav3.cache import CacheLayer_quant
    from exllamav3.modules import Attention, Linear
    hidden, gen, tensors = 1024, exl3.generator(1), {}
    sizes = dict(q_proj = (hidden, n_kv * group * head_dim), k_proj = (hidden, n_kv * head_dim),
                 v_proj = (hidden, n_kv * head_dim), o_proj = (n_kv * group * head_dim, hidden))
    for name, (k, n) in sizes.items():
        tensors |= exl3.checkpoint_tensors(f"attn.{name}", k, n, 4, gen)
    config = module_config(tensors, tmp_path)
    attn = Attention(config, "attn", 0, hidden, head_dim, n_kv * group, n_kv, None,
                     **{name: Linear(config, f"attn.{name}", k, n) for name, (k, n) in sizes.items()})
    config.stc.begin_deferred_load()
    attn.load(device)
    config.stc.end_deferred_load()
    config.stc.close()
    layer = CacheLayer_quant(config, attn, cache_id = 0, max_num_tokens = MAX_TOKENS, k_bits = bits[0], v_bits = bits[1])
    layer.alloc(device)
    return attn, layer


def fill(layer, spread, seed):
    """Any bit pattern is a valid payload. A large spread makes the attention sharp, and as the pages differ in scale the
    highest score then jumps along the way, which makes the kernels rescale their running sums"""
    torch.cuda.manual_seed_all(seed)
    for t in vars(layer).values():
        if isinstance(t, torch.Tensor):
            t.copy_(torch.rand_like(t) * torch.rand_like(t[:, :1, :1]) * spread) if t.is_floating_point() else t.random_(-2 ** 31, 2 ** 31 - 1)


def step(attn, layer, pages, bsz, q_len, past, spread, repeat = 1):
    """One forward over `past` tokens of random cache; the second sequence of a batch is half as long"""
    x = (torch.randn(bsz, q_len, attn.hidden_size, generator = exl3.generator(past + q_len)) * 0.02).half().to(attn.device)
    used = -(-(past + q_len) // PAGE_SIZE)
    lens = torch.tensor([past // (b + 1) for b in range(bsz)], dtype = torch.int32)
    fill(layer, spread, past)
    for _ in range(repeat):
        y = attn.forward(x, dict(attn_mode = "flash_attn", cache = layer, block_table = pages[: bsz * used].view(bsz, used),
                                 cache_seqlens = lens, positions = lens.clone(), causal = True, batch_shape = (bsz, MAX_TOKENS // bsz)))
    return y.float().cpu()


def check(out, ref, what):
    err = _rfn(out, ref)
    assert out.isfinite().all() and err < LIMIT, f"{what}: {err:.1e}"
    return err


@SHAPES
@torch.inference_mode()
def test_decode(device, tmp_path, head_dim, n_kv, group, bits):
    attn, layer = make_attn(tmp_path, device, head_dim, n_kv, group, bits)
    pages = torch.randperm(MAX_TOKENS // PAGE_SIZE, device = device, dtype = torch.int32)
    errs = []
    for case in [
        *((1, r, p, s) for r in (1, 2, 4, 5, 8) for p, s in ((1, 0.5), (255, 0.5), (256, 4.0), (9000, 0.01), (9000, 40.0), (30001, 1.0))),
        *((2, r, p, 0.3) for r in (1, 3, 5) for p in (3, 9001)),        # empty splits in the second sequence
    ]:
        with mutated([attn_mod], "_bc_attn_enable", False), mutated([triton_paged], "paged_attn_triton_decode", exact_attention):
            ref = step(attn, layer, pages, *case)
        with mutated([attn_mod], "_bc_attn_enable", True):
            out = step(attn, layer, pages, *case, repeat = 2)           # the second step replays the slot
        errs.append(check(out, ref, case))
    assert len(cuda_paged._kernels) == 6 and None not in cuda_paged._kernels.values()       # one per q_len, all compiled
    print(f"largest error {max(errs):.1e}")
    attn.unload()


@torch.inference_mode()
def test_decode_falls_back(device, tmp_path, monkeypatch):
    """A kernel that cannot be built leaves the slot to Triton"""
    def fail(*_):
        raise RuntimeError("no compiler")
    monkeypatch.setattr(cuda_paged, "compile_image", fail)
    attn, layer = make_attn(tmp_path, device, 128, 2, 4, (6, 5))
    pages = torch.arange(MAX_TOKENS // PAGE_SIZE, device = device, dtype = torch.int32)
    with mutated([attn_mod], "_bc_attn_enable", False), mutated([triton_paged], "paged_attn_triton_decode", exact_attention):
        ref = step(attn, layer, pages, 1, 5, 9000, 0.5)
    with mutated([attn_mod], "_bc_attn_enable", True):
        check(step(attn, layer, pages, 1, 5, 9000, 0.5, repeat = 2), ref, "Triton")
    assert cuda_paged._failed
    attn.unload()


@SHAPES
@torch.inference_mode()
def test_prefill(device, monkeypatch, head_dim, n_kv, group, bits):
    errs = []
    for window in (16, triton_paged._qc_staging_pages):     # a small one: most of the partials carry over from window to window
        monkeypatch.setattr(triton_paged, "_qc_staging_pages", window)
        for case in [
            (1, 17, 600, 1.0), (1, 40, 5000, 1.0), (1, 100, 8192, 4.0), (1, 300, 4095, 0.01), (1, 700, 9001, 1.0), (1, 700, 9001, 40.0), (1, 1025, 0, 1.0),
            (2, 33, 9000, 1.0), (2, 300, 8300, 4.0),
        ]:
            chunk = random_chunk(device, head_dim, n_kv, group, bits, *case)
            errs.append(check(triton_paged.paged_attn_triton_prefill(**chunk).float(), exact_attention(**chunk).float(), (window, *case)))
    assert len(cuda_paged._kernels) == 3 and None not in cuda_paged._kernels.values()       # one per number of warps, all compiled
    print(f"largest error {max(errs):.1e}")


@torch.inference_mode()
def test_prefill_repeats(device):
    """The same chunk gives the same bits every time: a race between the tiles' reads and their refill shows here long before it exceeds LIMIT"""
    for q_len, past, repeat in ((17, 9000, 400), (60, 30000, 150), (100, 9000, 150), (700, 9000, 40)):
        chunk = random_chunk(device, 256, 4, 6, (6, 5), 1, q_len, past, 1.0)
        first = triton_paged.paged_attn_triton_prefill(**chunk).clone()
        differ = sum(((triton_paged.paged_attn_triton_prefill(**chunk) != first).any() for _ in range(repeat)), torch.zeros((), device = device))
        assert not differ, f"{q_len} new tokens after {past}: {int(differ)} of {repeat} runs differ"


@torch.inference_mode()
def test_prefill_falls_back(device, monkeypatch):
    """Chunks the kernels do not cover, and all of them if they cannot be built, are left to Triton"""
    chunk = random_chunk(device, 128, 2, 4, (6, 5), 1, 300, 3000, 0.5)
    small = random_chunk(device, 128, 2, 4, (6, 5), 1, 100, 200, 0.5)
    triton_paged.paged_attn_triton_prefill(**chunk, window_size = 1024)
    with mutated([triton_paged], "_qc_staging", 0):
        triton_paged.paged_attn_triton_prefill(**chunk)
    check(triton_paged.paged_attn_triton_prefill(**small).float(), exact_attention(**small).float(), "small")
    assert not cuda_paged._kernels
    monkeypatch.setattr(cuda_paged, "compile_image", lambda *_: (_ for _ in ()).throw(RuntimeError("no compiler")))
    check(triton_paged.paged_attn_triton_prefill(**chunk).float(), exact_attention(**chunk).float(), "Triton")
    assert cuda_paged._failed
