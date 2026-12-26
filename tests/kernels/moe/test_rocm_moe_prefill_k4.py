"""
RDNA fused MoE prefill mainloop (EXL3_ROCM_MOE_PIPE + EXL3_ROCM_MOE_PIPE_OPT): experts of
1..128 rows (the EXL3_MOE_FUSED_ROWS tier of a 4k prefill, plus a > 128-row remainder case) at the
Qwen3-Next-style shapes H = 2560 / I = 640 (N = 128 tile, OPT active) and H = 2048 / I = 512
(N = 256 tile, stays on plain pipe), K = 4 and K = 5 bits, mcg and mul1 codebooks. The OPT
instances (wide 80 / 96 / 128-row tiles and double-buffered B staging in 32 KB LDS for N = 128)
must be BIT-IDENTICAL to the plain pipelined kernel (EXL3_ROCM_MOE_PIPE_OPT=0) for the same
launch, bit-reproducible across runs, and match the dense expert-MLP reference to fp16
partial-sum rounding.
"""
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from testlib.exl3 import rand_experts
from testlib.moe import contiguous_layout, expert_mlp_ref, expert_ptr_tables, experts_to, moe_buffers

pytestmark = pytest.mark.skipif(torch.version.hip is None, reason = "RDNA-only pipelined MoE mainloop")


@pytest.fixture(autouse = True)
def _pin_fp16_pipe(monkeypatch):
    # The fp16 pipelined mainloop both under test; keep the RDNA4-default INT8 path and the
    # non-pipelined fallback out of the way and let the env under test (EXL3_ROCM_MOE_PIPE_OPT) vary.
    monkeypatch.setenv("EXL3_ROCM_MOE_INT8", "0")
    monkeypatch.setenv("EXL3_ROCM_MOE_PIPE", "1")


def _run_case(device, monkeypatch, seed, H, I, K, mul1, counts, cap):
    gen = torch.Generator().manual_seed(seed)
    E = len(counts)
    ex = experts_to(rand_experts(E, H, I, K, gen), device)
    A = sum(counts)
    y = (torch.randn((A, H), generator = gen) * 0.05).half().to(device)
    weight_sorted = (torch.rand((A,), generator = gen) * 0.5 + 0.5).half().to(device)
    token_sorted, expert_count, starts = contiguous_layout(counts, device)
    bufs = moe_buffers(H, I, cap, device)
    tabs = expert_ptr_tables(ex, device)
    cb_flags = (not mul1, mul1) * 3

    def run(opt):
        scratch = torch.full((A, H), float("nan"), dtype = torch.float, device = device)
        out = torch.zeros((A, H), dtype = torch.float, device = device)
        monkeypatch.setenv("EXL3_ROCM_MOE_PIPE_OPT", "1" if opt else "0")
        ext.exl3_moe(y, out, expert_count, token_sorted, weight_sorted, *bufs, 0, K, K, K,
                     *tabs["g"], *tabs["u"], *tabs["d"], *cb_flags, 0.0, 0.0, E,
                     scratch, starts.clone(), 1, cap, 16, None)
        torch.cuda.synchronize()
        return scratch

    o_off = run(False)
    o_on1 = run(True)
    o_on2 = run(True)
    assert not torch.isnan(o_on1).any(), "fused tier left untouched rows"
    assert torch.equal(o_on1, o_on2), "OPT path is not bit-reproducible"
    assert torch.equal(o_off, o_on1), (
        f"OPT vs plain pipe: max diff {(o_off - o_on1).abs().max().item():.3e}"
    )

    ref = torch.zeros((A, H), dtype = torch.float, device = device)
    pos = 0
    for e in range(E):
        rows = y[pos : pos + counts[e]]
        ref[pos : pos + counts[e]] = expert_mlp_ref(ex, e, rows, K, codebook = "mul1" if mul1 else "mcg") \
            * weight_sorted[pos : pos + counts[e]].float().unsqueeze(1)
        pos += counts[e]
    scale = ref.abs().max().item()
    err = (o_on1 - ref).abs().max().item()
    assert err <= 1e-2 * scale, f"max err {err:.3e} vs scale {scale:.3e}"


PREFILL_SIZES = [1, 15, 16, 17, 32, 48, 64, 65, 80, 96, 128]


@pytest.mark.parametrize("H,I", [(2560, 640), (2048, 512)], ids = ["H2560_I640_n128", "H2048_I512_n256"])
@pytest.mark.parametrize("K", [4, 5])
@pytest.mark.parametrize("mul1", [True, False], ids = ["cb2_mul1", "cb1_mcg"])
def test_prefill_tile_tiers_bit_parity(device, monkeypatch, H, I, K, mul1):
    # One expert per row-tile boundary of the OPT dispatch: the 16/32/48/64 tiers, the new
    # 80 / 96 / 128 tiers (65, 80, 81..96, 97..128) and the off-by-one edges below them.
    _run_case(device, monkeypatch, 4000 + K * 10 + (0 if mul1 else 1), H, I, K, mul1, PREFILL_SIZES, 128)


def test_prefill_over_128_rows(device, monkeypatch):
    # Experts above the 128-row tile run it plus the remainder tier on the N = 128 OPT path;
    # parity must hold for the multi-pass loop as well. cap 200 keeps them inside the fused kernel's
    # capacity check.
    _run_case(device, monkeypatch, 4711, 2560, 640, 4, True, [129, 140, 193, 200], 200)
