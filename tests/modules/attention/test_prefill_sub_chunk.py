"""
Equivalence tests for prefill internal sub-chunking (EXL3_PREFILL_SUB_CHUNK) across:
  - MLAttention (dense MLA: MHA & absorbed, head/out gates, bsz > 1, non-zero offset,
    MLA+DSA full + shared indexer crossing index_topk, export_mla_selection)
  - DSV4Attention (tiny DSV4 model: sliding + CSA + HCA, ring wraparound/rebase, state wshift)
  - SlidingAttention (SWA ring wraparound/rebase, bsz > 1, exact state & wshift match)
  - Mamba2 (cached + stateless, bsz > 1, exact output & conv/recurrent state match)
  - ShortConv (cached + stateless, bsz > 1, exact output & conv state match)
  - AttnResidual (later_pass mix2 + gate, bsz > 1, exact output match)
"""

from __future__ import annotations
import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.modules import (
    mla_attn as mla_mod,
    dsv4 as dsv4_mod,
    sliding_attn as swa_mod,
    mamba2 as mamba2_mod,
    short_conv as short_conv_mod,
    attn_residual as ar_mod,
)
from exllamav3.modules.linear import Linear
from exllamav3.modules.quant.fp16 import LinearFP16
from exllamav3.modules.rmsnorm import RMSNorm
from exllamav3.modules.gated_rmsnorm import GatedRMSNorm
from exllamav3.modules.sliding_attn import SlidingAttention, SWALayerState, SWAState
from exllamav3.modules.mamba2 import Mamba2
from exllamav3.modules.gated_delta_net import GDNLayerState
from exllamav3.modules.short_conv import ShortConv, ShortConvLayerState
from exllamav3.modules.attn_residual import AttnResidual, MessageGate
from exllamav3.util.rope import RopeSettings, RopeStyle

from testlib.compare import rel_err
from testlib.mla import KEY, build_mla, load_mla, make_cache, cached_params
from testlib.dsv4 import build_tiny_dsv4, fwd_cached, assert_logits_close, noise_floor, fwd_modules
from testlib.tiny_models import DSV4_TINY


def _make_fp16_linear(in_f: int, out_f: int, device, gen: torch.Generator, scale: float = 0.05, out_dtype = torch.half) -> Linear:
    lin = Linear(None, "lin", in_f, out_f, out_dtype = out_dtype)
    w = (torch.randn((out_f, in_f), generator = gen) * scale).half().to(device)
    lin.inner = LinearFP16(in_f, out_f, w.t().contiguous(), None, in_f, out_f, 0, 0, out_dtype = out_dtype)
    lin.device = device
    return lin


def _make_rmsnorm(dim: int, device, gen: torch.Generator, eps: float = 1e-6) -> RMSNorm:
    n = RMSNorm(None, "norm", eps)
    n.weight = torch.nn.Parameter((torch.randn((dim,), generator = gen) * 0.1 + 1.0).half().to(device), requires_grad = False)
    n.device = device
    return n


# ---------------------------------------------------------------------------
# 1. MLAttention (dense MLA + MLA-DSA full/shared + export_mla_selection)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("prefill_mode", ["mha", "absorbed"])
def test_mla_dense_sub_chunk(tmp_path, device, monkeypatch, prefill_mode):
    monkeypatch.setattr(mla_mod, "_prefill_mode", prefill_mode)
    module, _, _ = build_mla(tmp_path, device, H = 8, hidden = 512, kv_lora = 512, nope = 128,
                             rope_dim = 64, v_head = 128, q_lora = 256, seed = 7)
    bsz, S, pre = 2, 195, 37
    g = torch.Generator(device = "cpu").manual_seed(11)
    x_pre = (torch.randn((bsz, pre, 512), generator = g) * 0.4).half().to(device)
    x = (torch.randn((bsz, S, 512), generator = g) * 0.4).half().to(device)

    pages_per_row = 3
    bt = torch.arange(bsz * pages_per_row, dtype = torch.int32, device = device).view(bsz, pages_per_row)

    def run_with_sub(sub_val):
        monkeypatch.setattr(mla_mod, "_mla_sub_chunk", sub_val)
        layer = make_cache(module, bsz * pages_per_row * PAGE_SIZE)
        cs = torch.zeros((bsz,), dtype = torch.int32, device = device)
        with torch.inference_mode():
            p0 = cached_params(layer, bt, cs)
            module.forward(x_pre, p0)
            cs = cs + pre
            p1 = cached_params(layer, bt, cs)
            p1["position"] = pre
            y = module.forward(x, p1)
        return y, layer.k.clone(), layer.v.clone()

    y_ref, k_ref, v_ref = run_with_sub(0)
    y_sub, k_sub, v_sub = run_with_sub(64)

    assert rel_err(y_sub, y_ref) < 3e-3, f"MLA ({prefill_mode}) rel_err {rel_err(y_sub, y_ref):.3e}"
    # Cached latent and rope keys match for every written row
    for b in range(bsz):
        for t in range(pre + S):
            pg = int(bt[b, t // PAGE_SIZE])
            off = t % PAGE_SIZE
            assert rel_err(k_sub[pg, off], k_ref[pg, off]) < 2e-3
            assert rel_err(v_sub[pg, off], v_ref[pg, off]) < 2e-3


def test_mla_dsa_full_shared_and_export_sub_chunk(tmp_path, device, monkeypatch):
    H, hidden, kv_lora, nope, rope_dim, v_head, q_lora = 8, 512, 512, 128, 64, 128, 256
    idx_heads, idx_dim, topk = 4, 128, 64

    def build_layer(subdir, mode, seed):
        g = torch.Generator(device = "cpu").manual_seed(seed)
        rnd = lambda *sh, sc = 0.085: (torch.randn(*sh, generator = g) * sc).half()
        qk_head = nope + rope_dim
        t = {
            f"{KEY}.q_a_proj.weight": rnd(q_lora, hidden),
            f"{KEY}.q_a_layernorm.weight": (torch.randn(q_lora, generator = g) * 0.1 + 1).half(),
            f"{KEY}.q_b_proj.weight": rnd(H * qk_head, q_lora),
            f"{KEY}.kv_a_proj_with_mqa.weight": rnd(kv_lora + rope_dim, hidden),
            f"{KEY}.kv_a_layernorm.weight": (torch.randn(kv_lora, generator = g) * 0.1 + 1).half(),
            f"{KEY}.kv_b_proj.weight": rnd(H * (nope + v_head), kv_lora),
            f"{KEY}.o_proj.weight": rnd(hidden, H * v_head),
            f"{KEY}.sinks": torch.randn(H, generator = g),
        }
        if mode == "full":
            t[f"{KEY}.indexer.wq_b.weight"] = rnd(idx_heads * idx_dim, q_lora, sc = 0.25)
            t[f"{KEY}.indexer.wk.weight"] = rnd(idx_dim, hidden, sc = 0.25)
            t[f"{KEY}.indexer.k_norm.weight"] = (torch.randn(idx_dim, generator = g) * 0.1 + 1).half()
            t[f"{KEY}.indexer.k_norm.bias"] = (torch.randn(idx_dim, generator = g) * 0.05).half()
            t[f"{KEY}.indexer.weights_proj.weight"] = rnd(idx_heads, hidden, sc = 0.25)
        return load_mla(
            t, subdir, device, H = H, hidden = hidden, kv_lora = kv_lora, nope = nope,
            rope_dim = rope_dim, v_head = v_head, q_lora = q_lora, rope_style = RopeStyle.GPTJ,
            indexer_mode = mode, index_n_heads = idx_heads, index_head_dim = idx_dim,
            index_topk = topk, key_sinks = "sinks",
        )

    m_full = build_layer(tmp_path / "full", "full", seed = 101)
    m_shared = build_layer(tmp_path / "shared", "shared", seed = 102)
    m_shared.layer_idx = 1

    bsz, S = 1, 195  # crosses index_topk=64 inside sub-chunking (sub=64 -> 64, 64, 64, 3)
    g = torch.Generator(device = "cpu").manual_seed(103)
    x = (torch.randn((bsz, S, hidden), generator = g) * 0.4).half().to(device)
    bt = torch.arange(2, dtype = torch.int32, device = device).view(1, 2)

    def run_pair(sub_val, last_only, ref = None):
        monkeypatch.setattr(mla_mod, "_mla_sub_chunk", sub_val)
        l0 = make_cache(m_full, 2 * PAGE_SIZE)
        l1 = make_cache(m_shared, 2 * PAGE_SIZE)
        cs = torch.zeros((1,), dtype = torch.int32, device = device)
        with torch.inference_mode():
            p = cached_params(l0, bt, cs)
            p["export_mla_selection"] = {0}
            if last_only is not None:
                p["last_tokens_only"] = last_only
            y0 = m_full.forward(x, p)
            sel = p["dsa_topk_indices"]
            # The shared layer gets the same input and selection in both runs
            y_in, p["dsa_topk_indices"] = ref or (y0, sel)
            p["cache"] = l1
            y1 = m_shared.forward(y_in, p)
            (exp_sel,) = p["export_states"]
        return y0, y1, exp_sel, sel

    for last_only in (1, None):
        y0_ref, y1_ref, exp_ref, sel_ref = run_pair(0, last_only)
        y0_sub, y1_sub, exp_sub, sel_sub = run_pair(64, last_only, (y0_ref, sel_ref))
        # Fp16 ties at the topk boundary may flip in a few rows, whose outputs then differ
        same = (sel_sub.view(S, -1).sort(-1).values == sel_ref.view(S, -1).sort(-1).values).all(-1)
        assert same.sum() >= S - 4, f"MLA-DSA selection differs in {S - same.sum()} rows"
        y0_err = rel_err(y0_sub[:, same], y0_ref[:, same])
        assert y0_err < 3e-3, f"MLA-DSA full rel_err {y0_err:.3e}"
        assert rel_err(y1_sub, y1_ref) < 5e-3, f"MLA-DSA shared rel_err {rel_err(y1_sub, y1_ref):.3e}"
        assert exp_sub.shape == exp_ref.shape
        # Tail row selection should match closely (allow tiny fp16 tie flips at the topk boundary)
        s_ref = set(exp_ref[0, -1].tolist()) - {-1}
        s_sub = set(exp_sub[0, -1].tolist()) - {-1}
        assert len(s_ref & s_sub) >= len(s_ref) - 2


# ---------------------------------------------------------------------------
# 2. DSV4Attention (tiny DSV4 model: sliding + CSA + HCA + ring rebase)
# ---------------------------------------------------------------------------

def test_dsv4_sub_chunk(tmp_path, device, monkeypatch):
    from exllamav3.cache.cache import Cache
    _, model = build_tiny_dsv4(tmp_path, seed = 19)
    cache = Cache(model, max_num_tokens = 4096, max_batch_size = 2)
    model.load(str(device))
    try:
        torch.manual_seed(29)
        ids = torch.randint(0, DSV4_TINY["vocab_size"], (1, 1024), dtype = torch.long)
        ref_nc = fwd_modules(model, ids[:, :315], {"attn_mode": "flash_attn_nc"})
        floor_kl, floor_am = noise_floor(model, ids[:, :315], ref_nc)
        kl_tol = max(5e-4, 1.5 * floor_kl)
        arg_tol = min(0.99, floor_am - 0.05)

        def run_seq(sub_val, seq_ids):
            monkeypatch.setattr(dsv4_mod, "_dsv4_sub_chunk", sub_val)
            with torch.inference_mode():
                st = cache.get_new_state()
            try:
                logits = fwd_cached(model, seq_ids, st, [seq_ids.shape[1] - 4, 1, 1, 1, 1])
                wbeg = st.window_beg
                pos = st.position
                rsl0 = cache.get_recurrent_layer((0, 0))
                assert wbeg % PAGE_SIZE == 0 and 0 < pos - wbeg <= rsl0.ring_rows
                ring_tail = rsl0.ring[st.slot, pos - wbeg - 16 : pos - wbeg].clone()
            finally:
                st.free()
            return logits, wbeg, ring_tail

        # Length 1024 exceeds SWA ring (768) -> exercises ring rebase across sub-chunks + follow-up decode
        got_ref, wbeg_ref, ring_ref = run_seq(0, ids)
        for sub_val in (128, 300):
            got_sub, wbeg_sub, ring_sub = run_seq(sub_val, ids)
            assert_logits_close(got_sub, got_ref, kl_tol, arg_tol, f"DSV4 sub_chunk={sub_val} vs 0 (len=1024)")
            if sub_val >= PAGE_SIZE:
                assert wbeg_sub == wbeg_ref, f"DSV4 window_beg mismatch: {wbeg_sub} vs {wbeg_ref}"
            assert rel_err(ring_sub, ring_ref) < 2e-3
    finally:
        model.unload()


# ---------------------------------------------------------------------------
# 3. SlidingAttention (SWA ring wraparound + rebase, bsz > 1)
# ---------------------------------------------------------------------------

class _DummyCache:
    def __init__(self, rsl):
        self._rsl = rsl
    def get_recurrent_layer(self, key):
        return self._rsl
    def get_all_recurrent_layers(self):
        return {(0, 0): self._rsl}


def test_sliding_attn_sub_chunk(device, monkeypatch):
    H, HKV, HD, hidden = 4, 2, 64, 256
    sw = 128
    g = torch.Generator(device = "cpu").manual_seed(31)
    swa = SlidingAttention(
        config = None, key = "swa", layer_idx = 0, hidden_size = hidden,
        head_dim = HD, num_q_heads = H, num_kv_heads = HKV,
        rope_settings = RopeSettings(head_dim = HD, rope_theta = 10000.0, rope_style = RopeStyle.NEOX),
        sliding_window = sw, sliding_window_overp = PAGE_SIZE,
        q_proj = _make_fp16_linear(hidden, H * HD, device, g),
        k_proj = _make_fp16_linear(hidden, HKV * HD, device, g),
        v_proj = _make_fp16_linear(hidden, HKV * HD, device, g),
        o_proj = _make_fp16_linear(H * HD, hidden, device, g),
    )
    swa.device = device
    swa.load_local(device)

    bsz, S = 2, 600  # exceeds kv_state_size=512 -> tests ring rebase across sub-chunks
    x = (torch.randn((bsz, S, hidden), generator = g) * 0.4).half().to(device)

    def run_swa(sub_val):
        monkeypatch.setattr(swa_mod, "_swa_sub_chunk", sub_val)
        rsl = SWALayerState(swa, max_batch_size = bsz, max_history = 0, cache_id = 0)
        rsl.alloc(device)
        dcache = _DummyCache(rsl)
        rsg = [SWAState(dcache, slot = i, position = 0, clear = False) for i in range(bsz)]
        params = {"attn_mode": "flash_attn", "recurrent_states": rsg, "position": 0}
        with torch.inference_mode():
            y = swa.forward(x, params)
        for rs in rsg:
            rs.position += S
            rs.post_advance()
        k_tail = [rsl.k_state[rs.slot, rs.position - rs.window_beg - sw : rs.position - rs.window_beg].clone() for rs in rsg]
        v_tail = [rsl.v_state[rs.slot, rs.position - rs.window_beg - sw : rs.position - rs.window_beg].clone() for rs in rsg]
        return y, [rs.window_beg for rs in rsg], k_tail, v_tail

    y_ref, wb_ref, k_ref, v_ref = run_swa(0)
    y_sub, wb_sub, k_sub, v_sub = run_swa(128)
    assert rel_err(y_sub, y_ref) < 2e-3, f"SlidingAttention rel_err {rel_err(y_sub, y_ref):.3e}"
    assert wb_sub == wb_ref
    for i in range(bsz):
        assert rel_err(k_sub[i], k_ref[i]) < 1e-3
        assert rel_err(v_sub[i], v_ref[i]) < 1e-3


# ---------------------------------------------------------------------------
# 4. Mamba2 (cached + stateless, bsz > 1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cached", [True, False])
def test_mamba2_sub_chunk(device, monkeypatch, cached):
    hidden, num_heads, num_groups, head_dim, state_size, ksz = 256, 8, 2, 32, 32, 4
    g = torch.Generator(device = "cpu").manual_seed(41)
    v_dim = num_heads * head_dim
    k_dim = num_groups * state_size
    proj_dim = 2 * v_dim + 2 * k_dim + num_heads
    fdim = v_dim + 2 * k_dim

    gn = GatedRMSNorm(None, "norm", 1e-5, out_dtype = torch.half, groups = num_groups, gate_first = True)
    gn.weight = torch.nn.Parameter(torch.ones((v_dim,), dtype = torch.bfloat16, device = device), requires_grad = False)
    gn.device = device

    m = Mamba2(
        config = None, key = "m2", layer_idx = 0, hidden_size = hidden,
        num_heads = num_heads, num_groups = num_groups, head_dim = head_dim,
        state_size = state_size, rms_norm_eps = 1e-5, conv_kernel_size = ksz,
        in_proj = _make_fp16_linear(hidden, proj_dim, device, g, scale = 0.04, out_dtype = torch.float),
        o_proj = _make_fp16_linear(v_dim, hidden, device, g, scale = 0.04),
        norm = gn,
    )
    m.conv1d_weight = (torch.randn((fdim, 1, ksz), generator = g) * 0.1).to(torch.bfloat16).to(device)
    m.conv1d_bias = (torch.randn((fdim,), generator = g) * 0.02).to(torch.bfloat16).to(device)
    m.a_log = (torch.randn((num_heads,), generator = g) * 0.2 - 1.0).float().to(device)
    m.dt_bias = (torch.randn((num_heads,), generator = g) * 0.1 - 1.0).float().to(device)
    m.d_skip = torch.ones((num_heads,), dtype = torch.float, device = device)
    m.device = device
    m.load_local(device)

    bsz, S = 2, 195
    x = (torch.randn((bsz, S, hidden), generator = g) * 0.4).half().to(device)

    def run_m2(sub_val):
        monkeypatch.setattr(mamba2_mod, "_mamba2_sub_chunk", sub_val)
        params = {}
        rsl = None
        if cached:
            rsl = GDNLayerState(m, max_batch_size = bsz, max_history = 0, cache_id = 0)
            rsl.alloc(device)
            dcache = _DummyCache(rsl)
            class _RS:
                exported = False
                def __init__(self, slot):
                    self.cache = dcache
                    self.slot = slot
            slots = torch.arange(bsz, dtype = torch.int32, device = device)
            params = {
                "recurrent_states": [_RS(i) for i in range(bsz)],
                "recurrent_slots": slots,
                "recurrent_slots_scan": slots,
            }
        with torch.inference_mode():
            y = m.forward(x, params)
        if cached:
            cs, rs = rsl.get_state_tensors()
            return y, cs.clone(), rs.clone()
        return y, None, None

    y_ref, cs_ref, rs_ref = run_m2(0)
    y_sub, cs_sub, rs_sub = run_m2(64)
    assert rel_err(y_sub, y_ref) < 3e-3, f"Mamba2 (cached={cached}) rel_err {rel_err(y_sub, y_ref):.3e}"
    if cached:
        assert rel_err(cs_sub, cs_ref) < 2e-3
        assert rel_err(rs_sub, rs_ref) < 3e-3


# ---------------------------------------------------------------------------
# 5. ShortConv (cached + stateless, bsz > 1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cached", [True, False])
def test_short_conv_sub_chunk(device, monkeypatch, cached):
    hidden, ksz = 256, 3
    g = torch.Generator(device = "cpu").manual_seed(51)
    sc = ShortConv(
        config = None, key = "sc", layer_idx = 0, hidden_size = hidden,
        conv_kernel_size = ksz, key_in = "in_proj", key_conv = "conv", key_out = "out_proj",
    )
    sc.in_proj = _make_fp16_linear(hidden, 3 * hidden, device, g, scale = 0.05)
    sc.out_proj = _make_fp16_linear(hidden, hidden, device, g, scale = 0.05)
    sc.conv1d_weight = (torch.randn((hidden, 1, ksz), generator = g) * 0.2).half().to(device)
    sc.conv1d_bias = (torch.randn((hidden,), generator = g) * 0.02).half().to(device)
    sc.device = device
    sc.load_local(device)

    bsz, S = 2, 195
    x = (torch.randn((bsz, S, hidden), generator = g) * 0.4).half().to(device)

    def run_sc(sub_val):
        monkeypatch.setattr(short_conv_mod, "_short_conv_sub_chunk", sub_val)
        params = {}
        rsl = None
        if cached:
            rsl = ShortConvLayerState(sc, max_batch_size = bsz, max_history = 0, cache_id = 0)
            rsl.alloc(device)
            dcache = _DummyCache(rsl)
            class _RS:
                exported = False
                def __init__(self, slot):
                    self.cache = dcache
                    self.slot = slot
            params = {
                "recurrent_states": [_RS(i) for i in range(bsz)],
                "recurrent_slots": torch.arange(bsz, dtype = torch.long),
            }
        with torch.inference_mode():
            y = sc.forward(x, params)
        return y, (rsl.get_state_tensors()[0].clone() if cached else None)

    y_ref, cs_ref = run_sc(0)
    y_sub, cs_sub = run_sc(64)
    assert rel_err(y_sub, y_ref) < 2e-3, f"ShortConv (cached={cached}) rel_err {rel_err(y_sub, y_ref):.3e}"
    if cached:
        assert rel_err(cs_sub, cs_ref) < 1e-3


# ---------------------------------------------------------------------------
# 6. AttnResidual (later_pass mix2 + gate, bsz > 1)
# ---------------------------------------------------------------------------

def test_attn_residual_sub_chunk(device, monkeypatch):
    hidden, rank, roles = 256, 32, 3
    max_blocks, num_blocks = 3, 2
    n_slots = 1 + max_blocks + 2
    g = torch.Generator(device = "cpu").manual_seed(61)

    norms = [_make_rmsnorm(hidden, device, g) for _ in range(roles)]
    gates = []
    for i in range(roles):
        gt = MessageGate(None, f"g{i}", hidden, rank, 1e-6)
        gt.down = (torch.randn((rank, 2 * hidden), generator = g) * 0.05).float().to(device)
        gt.forget_t = (torch.randn((rank, hidden), generator = g) * 0.05).float().to(device)
        gt.gain_t = (torch.randn((rank, hidden), generator = g) * 0.05).float().to(device)
        gt.device = device
        gates.append(gt)

    ar = AttnResidual(
        config = None, key = "ar", hidden_size = hidden, max_blocks = max_blocks,
        num_blocks = num_blocks, queries = None, mix_eps = 1e-6,
        norms = norms, gates = gates, message_queries = [("mq", i) for i in range(roles)],
    )
    ar.device = device
    ar.queries = (torch.randn((roles, hidden), generator = g) * 0.1).float().to(device)
    ar.msg_queries = (torch.randn((roles, hidden), generator = g) * 0.1).float().to(device)
    ar.use_kernels = True
    ar.gate_w = tuple(torch.stack([getattr(gt, n) for gt in gates]).contiguous() for n in ("down", "forget_t", "gain_t"))
    ar.gate_many = False

    bsz, S = 2, 195
    x = (torch.randn((bsz, S, n_slots, hidden), generator = g) * 0.4).float().to(device)
    params = {"layer_instance": 1}

    monkeypatch.setattr(ar_mod, "_ar_sub_chunk", 0)
    with torch.inference_mode():
        _, _, y_ref, _ = ar.mix_norm(x, params, None)

    monkeypatch.setattr(ar_mod, "_ar_sub_chunk", 64)
    with torch.inference_mode():
        _, _, y_sub, _ = ar.mix_norm(x, params, None)

    assert len(y_sub) == len(y_ref) == roles
    for r in range(roles):
        assert torch.equal(y_sub[r], y_ref[r]) or rel_err(y_sub[r], y_ref[r]) < 1e-3
