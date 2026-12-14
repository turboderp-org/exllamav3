"""
Runtime LoRA on BC_LinearEXL3. The graph-captured decode blocks add an adapter through the projection's C++ object
(BC_LinearEXL3.lora_gr: the lora_a / lora_b kernels behind Linear.lora_sync), which run_lora exposes eagerly. It
must match the unfused reference Linear.apply_lora computes, y + x @ A.T @ B, for fp16 and fp32 outputs, row counts
up to the BC_LoRA::MAX_ROWS scratch (the largest graphed shape) and no further, adapters stacked along the rank dim, and
a padded adapter over a narrower activation (the python path's zero-extension is never staged here).

Linear.lora_sync is the hand-off the module dispatch guards (lora_graphed) rely on: it mirrors the attached dicts
into the C++ object, declines what the kernels can't take (odd dtypes, mismatched shapes, a modules_to_save
full-weight override) so the module falls back to the unfused path, and detaches once the dicts empty. Unquantized
linears (BC_LinearFP16: the GDN b/a projections, headwise gates) carry the same component. Modules are built from
random tensors through the real loader.
"""

import pytest
import torch

from exllamav3.modules import Linear
from exllamav3.modules.linear import lora_graphed, has_runtime_lora

from testlib.checkpoint import module_config
from testlib.exl3 import checkpoint_tensors, generator

KEY = "model.layers.0.self_attn.q_proj"
MAX_ROWS = 128   # BC_LoRA::MAX_ROWS


def build(directory, device, k, n, K = 4, codebook = "mul1", bias = False, seed = 1):
    t = checkpoint_tensors(KEY, k, n, K, generator(seed), codebook = codebook, bias = bias)
    module = Linear(module_config(t, directory, no_reconstruct = True), KEY, k, n)
    module.load(device)
    assert module.quant_type == "exl3" and module.inner.bc is not None
    return module


def adapter(k, n, r, gen, device, std = 0.05):
    """(A [r, in], B [r, out]) in the orientation LoRA registers on a Linear (PEFT's A, B carries the scale)"""
    a = (torch.randn(r, k, generator = gen) * std).half().to(device)
    b = (torch.randn(r, n, generator = gen) * std).half().to(device)
    return a, b


def delta_ref(x, a, b):
    """fp32 x @ A.T @ B over the rows of x (x may be narrower than A: the extra A columns multiply nothing)"""
    xf = x.float().view(-1, x.shape[-1])
    return xf @ a.float()[:, :xf.shape[1]].T @ b.float()


def rel_max_err(got, ref) -> float:
    return ((got.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-6)).item()


@pytest.mark.parametrize("rows", [1, 2, 7, 16, MAX_ROWS])
@pytest.mark.parametrize("out_fp32", [False, True])
@torch.inference_mode()
def test_run_lora_matches_reference(tmp_path, device, rows, out_fp32):
    k, n, r = 2048, 512, 16
    module = build(tmp_path, device, k, n, bias = True)
    bc = module.inner.bc
    gen = generator(rows * 7 + out_fp32)
    a, b = adapter(k, n, r, gen, device)

    x = (torch.randn((1, rows, k), generator = gen) * 0.5).half().to(device)
    y = bc.run_alloc(x, n, out_fp32)          # the quantized product (plus bias), adapter-free
    assert not bc.has_lora()
    y_same = y.clone()
    bc.run_lora(x, y_same)                    # no adapter attached: a no-op
    assert torch.equal(y_same, y)

    bc.set_lora(a, b)
    assert bc.has_lora()
    y_lora = y.clone()
    bc.run_lora(x, y_lora)
    ref = y.float().view(-1, n) + delta_ref(x, a, b)
    err = rel_max_err(y_lora.view(-1, n), ref)
    # Fused tensor-core path (m > 8 || r > 32) quantizes intermediate t to fp16 for m16n8k16 MMA;
    # scalar path (m <= 8 && r <= 32) keeps fp32 t. Both stay well within 4e-3 relative max error.
    tol = 4e-3 if (not out_fp32 or rows > 8 or r > 32) else 1e-4
    assert err <= tol, f"rows {rows}: rel max err {err:.2e}"
    # The delta itself is what the kernels add, so it must also be visible against a zero base
    z = torch.zeros_like(y)
    bc.run_lora(x, z)
    assert rel_max_err(z.view(-1, n), delta_ref(x, a, b)) <= tol

    bc.set_lora(None, None)
    assert not bc.has_lora()
    y_off = y.clone()
    bc.run_lora(x, y_off)
    assert torch.equal(y_off, y)


@torch.inference_mode()
def test_row_limit_is_enforced(tmp_path, device):
    k, n, r = 512, 256, 8
    module = build(tmp_path, device, k, n)
    a, b = adapter(k, n, r, generator(3), device)
    module.inner.bc.set_lora(a, b)
    x = torch.randn((1, MAX_ROWS + 1, k), device = device).half()
    y = torch.zeros((1, MAX_ROWS + 1, n), device = device).half()
    with pytest.raises(RuntimeError):
        module.inner.bc.run_lora(x, y)


@torch.inference_mode()
def test_padded_adapter_over_narrow_activation(tmp_path, device):
    # in_features pads 2040 -> 2048; LoRA pads A to the padded width (zero columns), the activation stays 2040
    k, n, r = 2040, 256, 8
    module = build(tmp_path, device, k, n)
    assert module.in_features == 2048
    gen = generator(5)
    a, b = adapter(module.in_features, n, r, gen, device)
    a[:, k:] = 0
    module.inner.bc.set_lora(a, b)
    x = (torch.randn((1, 3, k), generator = gen) * 0.5).half().to(device)
    y = torch.zeros((1, 3, n), device = device, dtype = torch.float)
    module.inner.bc.run_lora(x, y)
    assert rel_max_err(y.view(-1, n), delta_ref(x, a, b)) <= 1e-4


@torch.inference_mode()
def test_lora_sync_hands_off_stacked_adapters(tmp_path, device):
    k, n = 1024, 512
    module = build(tmp_path, device, k, n)
    bc = module.inner.bc
    gen = generator(11)
    a1, b1 = adapter(k, n, 8, gen, device)
    a2, b2 = adapter(k, n, 24, gen, device)
    x = (torch.randn((1, 4, k), generator = gen) * 0.5).half().to(device)

    assert module.lora_sync() and lora_graphed(module, None) and not bc.has_lora()

    owner1, owner2 = object(), object()
    module.lora_a_tensors[owner1], module.lora_b_tensors[owner1] = a1, b1
    assert has_runtime_lora(module)
    assert module.lora_sync() and bc.has_lora()
    module.lora_a_tensors[owner2], module.lora_b_tensors[owner2] = a2, b2
    assert lora_graphed(module)               # re-syncs: the attached set changed
    assert bc.lora_a.shape == (32, k) and bc.lora_b.shape == (32, n)

    y = torch.zeros((1, 4, n), device = device, dtype = torch.float)
    bc.run_lora(x, y)
    ref = delta_ref(x, a1, b1) + delta_ref(x, a2, b2)
    assert rel_max_err(y.view(-1, n), ref) <= 1e-4

    # The python path (Linear.forward -> apply_lora) is the reference the graph path must agree with
    y_fwd = module.forward(x, {}, out_dtype = torch.float)
    y_base = bc.run_alloc(x, n, True)
    assert rel_max_err((y_fwd - y_base).view(-1, n), ref) <= 2e-2   # fp16 addmm on the python side

    # Detach: dicts emptied -> graphed again (no adapter), C++ object released its copy
    module.lora_a_tensors.pop(owner1); module.lora_b_tensors.pop(owner1)
    module.lora_a_tensors.pop(owner2); module.lora_b_tensors.pop(owner2)
    assert lora_graphed(module) and not bc.has_lora()


@torch.inference_mode()
def test_lora_sync_declines_what_the_kernels_cannot_take(tmp_path, device):
    k, n = 512, 256
    module = build(tmp_path, device, k, n)
    bc = module.inner.bc
    gen = generator(17)
    a, b = adapter(k, n, 8, gen, device)
    owner = object()

    # bf16 adapter: python path applies it (apply_lora casts), the kernels are fp16 only
    module.lora_a_tensors[owner], module.lora_b_tensors[owner] = a.bfloat16(), b.bfloat16()
    assert not module.lora_sync() and not lora_graphed(module) and not bc.has_lora()

    # Shape the C++ object would reject: declined python-side, no exception
    module.lora_a_tensors[owner], module.lora_b_tensors[owner] = a[:, :k - 16].contiguous(), b
    assert not lora_graphed(module) and not bc.has_lora()

    # A good adapter is taken, then unload clears everything
    module.lora_a_tensors[owner], module.lora_b_tensors[owner] = a, b
    assert lora_graphed(module) and bc.has_lora()
    module.unload()
    assert not module.lora_a_tensors and module._lora_graph_src == ()


@torch.inference_mode()
def test_strided_output_slice(tmp_path, device):
    # The GDN graph lands the b / a deltas on column slices of its merged (R, 2*Nv) static: lora_b
    # takes the row stride and leaves the other half untouched
    k, n, r = 512, 128, 8
    module = build(tmp_path, device, k, n)
    gen = generator(23)
    a, b = adapter(k, n, r, gen, device)
    module.inner.bc.set_lora(a, b)
    x = (torch.randn((2, 3, k), generator = gen) * 0.5).half().to(device)
    wide = torch.zeros((2, 3, 2 * n), device = device, dtype = torch.float)
    right = wide.narrow(-1, n, n)
    module.inner.bc.run_lora(x, right)
    assert torch.count_nonzero(wide[..., :n]) == 0, "the untouched half was written"
    assert rel_max_err(wide[..., n:].reshape(-1, n), delta_ref(x, a, b)) <= 1e-4
    bad = wide.transpose(0, 1).narrow(-1, 0, n)   # rows no longer uniformly strided
    with pytest.raises(RuntimeError):
        module.inner.bc.run_lora(x.transpose(0, 1).contiguous(), bad)


@torch.inference_mode()
def test_fp16_linear_hand_off(tmp_path, device):
    # An unquantized Linear (weight (in, out) fp16): same hand-off and kernels through BC_LinearFP16
    k, n, r = 512, 128, 8
    gen = generator(29)
    w = (torch.randn(n, k, generator = gen) * 0.05).half()                      # checkpoint orientation (out, in)
    module = Linear(module_config({f"{KEY}.weight": w}, tmp_path), KEY, k, n)
    module.load(device)
    assert module.quant_type == "fp16" and module.inner.bc is not None
    a, b = adapter(k, n, r, gen, device)
    owner = object()
    module.lora_a_tensors[owner], module.lora_b_tensors[owner] = a, b
    assert lora_graphed(module) and module.inner.bc.has_lora()
    x = (torch.randn((1, 5, k), generator = gen) * 0.5).half().to(device)
    y = torch.zeros((1, 5, n), device = device, dtype = torch.float)
    module.inner.bc.run_lora(x, y)
    assert rel_max_err(y.view(-1, n), delta_ref(x, a, b)) <= 1e-4
    module.lora_a_tensors.clear(); module.lora_b_tensors.clear()
    assert lora_graphed(module) and not module.inner.bc.has_lora()


@torch.inference_mode()
def test_apply_lora_trimmed_output_and_padded_input(tmp_path, device):
    # Linear pads in/out to 128; LoRA pads A/B to in_features/out_features; Linear.forward trims
    # the output to out_features_unpadded before calling apply_lora, and fused attention paths may
    # pass unpadded inputs. Both fp16 (addmm_) and fp32 fallback paths must handle the width mismatch.
    k_real, n_real, r = 200, 180, 8
    k_pad, n_pad = 256, 256
    t = checkpoint_tensors(KEY, k_pad, n_pad, 4, generator(31), codebook = "mul1")
    module = Linear(module_config(t, tmp_path, no_reconstruct = True), KEY, k_real, n_real, trim_padded_out = True)
    module.load(device)
    assert module.in_features == k_pad and module.out_features == n_pad
    assert module.in_features_unpadded == k_real and module.out_features_unpadded == n_real

    gen = generator(37)
    a = torch.zeros(r, k_pad, dtype = torch.half, device = device)
    a[:, :k_real] = (torch.randn(r, k_real, generator = gen) * 0.05).half().to(device)
    b = torch.zeros(r, n_pad, dtype = torch.half, device = device)
    b[:, :n_real] = (torch.randn(r, n_real, generator = gen) * 0.05).half().to(device)

    x_unpadded = (torch.randn(1, 3, k_real, generator = gen) * 0.5).half().to(device)
    y_base_h = module.forward(x_unpadded, {}, out_dtype = torch.half)
    y_base_f = module.forward(x_unpadded, {}, out_dtype = torch.float)
    assert y_base_h.shape[-1] == n_real and y_base_f.shape[-1] == n_real

    owner = object()
    module.lora_a_tensors[owner], module.lora_b_tensors[owner] = a, b
    y_lora_h = module.forward(x_unpadded, {}, out_dtype = torch.half)
    y_lora_f = module.forward(x_unpadded, {}, out_dtype = torch.float)
    ref = delta_ref(x_unpadded, a, b)[:, :n_real]
    # Compare against base + ref directly so fp16 ULP of the large base output does not dominate
    assert rel_max_err(y_lora_h.view(-1, n_real), y_base_h.view(-1, n_real).float() + ref) <= 2e-2
    assert rel_max_err((y_lora_f - y_base_f).view(-1, n_real), ref) <= 2e-2

    # Direct apply_lora with unpadded input width against padded A and trimmed output
    z = torch.zeros(3, n_real, dtype = torch.half, device = device)
    module.apply_lora(x_unpadded, z)
    assert rel_max_err(z, ref) <= 2e-2


@torch.inference_mode()
def test_lazy_scratch_allocation(tmp_path, device):
    # BC_LoRA::set() must not allocate the (128, R) fp32 scratch until the first eager gr() call,
    # so non-graphed Linears (routed MoE experts, lm_head) never waste VRAM on unused scratch.
    k, n, r = 512, 256, 64
    module = build(tmp_path, device, k, n, seed = 41)
    a, b = adapter(k, n, r, generator(43), device)
    x = torch.randn((1, 2, k), device = device).half()
    y = torch.zeros((1, 2, n), device = device).half()
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    module.inner.bc.set_lora(a, b)
    after_set = torch.cuda.memory_allocated(device)
    assert after_set == before, f"set_lora eagerly allocated {after_set - before} B of scratch"
    module.inner.bc.run_lora(x, y)
    after_run = torch.cuda.memory_allocated(device)
    assert after_run >= before + MAX_ROWS * r * 4
    module.inner.bc.set_lora(None, None)
    assert torch.cuda.memory_allocated(device) == before


@torch.inference_mode()
def test_kda_split_graph_non_lora_no_ba_crash(tmp_path, device):
    # Regression: BC_GatedDeltaNetSplit::run_bszN in KDA mode has no s.ba static; the replay path
    # must never dereference s.ba on KDA models (with or without a LoRA).
    from exllamav3.ext import exllamav3_ext as ext
    hs, nk, nv, kd, vd = 256, 2, 2, 128, 128
    qkv_dim = nk * kd * 2 + nv * vd
    v_dim = nv * vd
    qkv_m = build(tmp_path / "qkv", device, hs, qkv_dim, seed = 51)
    o_m = build(tmp_path / "o", device, v_dim, hs, seed = 52)
    norm_w = torch.ones(vd, dtype = torch.float, device = device)
    norm_bc = ext.BC_GatedRMSNorm(norm_w, 1e-6, 0.0, True)
    bc = ext.BC_GatedDeltaNetSplit(
        qkv_m.inner.bc,
        o_m.inner.bc,
        torch.zeros((nv, hs), dtype = torch.half, device = device),
        torch.zeros((kd, hs), dtype = torch.half, device = device),
        torch.zeros((nv * kd, kd), dtype = torch.half, device = device),
        torch.zeros((vd, hs), dtype = torch.half, device = device),
        torch.zeros((nv * vd, vd), dtype = torch.half, device = device),
        torch.zeros((nv * kd,), dtype = torch.bfloat16, device = device),
        torch.zeros((nv,), dtype = torch.float, device = device),
        0.0,
        nk, nv, kd, vd,
        torch.zeros((qkv_dim, 4), dtype = torch.bfloat16, device = device),
        None,
        norm_bc,
        1.0,
    )
    bsz, seq = 1, 1
    bc.configure_slot_kda(
        bsz, seq, False,
        torch.empty((bsz, seq, qkv_dim), dtype = torch.float, device = device),
        torch.empty((bsz, seq, nv, vd), dtype = torch.float, device = device),
        torch.empty((bsz, seq, nv), dtype = torch.float, device = device),
        torch.empty((bsz, seq, kd), dtype = torch.float, device = device),
        torch.empty((bsz, seq, nk * kd), dtype = torch.float, device = device),
        torch.empty((bsz, seq, vd), dtype = torch.float, device = device),
        torch.empty((bsz, seq, nv), dtype = torch.bfloat16, device = device),
        torch.empty((bsz, seq, nv, kd), dtype = torch.float, device = device),
        torch.empty((bsz, qkv_dim, seq), dtype = torch.bfloat16, device = device),
        torch.empty((bsz, seq, qkv_dim), dtype = torch.bfloat16, device = device),
        torch.empty((bsz, seq, nv, vd), dtype = torch.bfloat16, device = device),
        torch.empty((bsz, seq, v_dim), dtype = torch.half, device = device),
        torch.empty((bsz * seq, hs), dtype = torch.half, device = device),
        torch.empty((bsz * seq, v_dim), dtype = torch.half, device = device),
    )
    x = torch.randn((bsz, seq, hs), dtype = torch.half, device = device)
    y = torch.empty((bsz, seq, hs), dtype = torch.float, device = device)
    conv_state = torch.zeros((1, qkv_dim, 4), dtype = torch.bfloat16, device = device)
    rec_state = torch.zeros((1, 1, nv, kd, vd), dtype = torch.float, device = device)
    slots = torch.zeros((1,), dtype = torch.int32, device = device)
    # 3 runs: warmup (eager), capture, replay (previously crashed on replay via s.ba.stride(-1))
    for _ in range(3):
        bc.run_bszN(x, y, conv_state, rec_state, slots, slots, False, None)
    torch.cuda.synchronize(device)


@torch.inference_mode()
def test_lora_key_matching_and_rank_alpha_patterns(tmp_path, device):
    # Verify VL/text-only prefix fallback (model.layers.* -> model.language_model.layers.*),
    # rank_pattern / alpha_pattern / use_rslora per-module scaling, and fp32 pre-scaling precision.
    import json
    from safetensors.torch import save_file
    from exllamav3.model.lora import LoRA

    k, n = 256, 256
    key_q = "model.language_model.layers.0.self_attn.q_proj"
    key_v = "model.language_model.layers.0.self_attn.v_proj"
    tq = checkpoint_tensors(key_q, k, n, 4, generator(61), codebook = "mul1")
    tv = checkpoint_tensors(key_v, k, n, 4, generator(62), codebook = "mul1")
    cfg = module_config({**tq, **tv}, tmp_path / "m", no_reconstruct = True)
    mq = Linear(cfg, key_q, k, n)
    mv = Linear(cfg, key_v, k, n)
    mq.load(device); mv.load(device)

    class DummyModel:
        def __init__(self, mods):
            self._mods = mods
            self.modules_dict = None
        def __iter__(self):
            return iter(self._mods)

    model = DummyModel([mq, mv])
    adir = tmp_path / "adapter"
    adir.mkdir()
    # Save WITHOUT .language_model. prefix (text-only PEFT adapter on a VL checkpoint),
    # with different ranks (r=4 on q_proj, r=16 on v_proj) and alpha_pattern override on v_proj.
    aq = torch.ones((4, k), dtype = torch.bfloat16)
    bq = torch.ones((n, 4), dtype = torch.bfloat16) * 1e-3
    av = torch.ones((16, k), dtype = torch.bfloat16)
    bv = torch.ones((n, 16), dtype = torch.bfloat16) * 1e-3
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": aq,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": bq,
        "base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight": av,
        "base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight": bv,
    }, str(adir / "adapter_model.safetensors"))
    with open(adir / "adapter_config.json", "w", encoding = "utf8") as f:
        json.dump({
            "peft_type": "LORA",
            "r": 4,
            "lora_alpha": 8.0,
            "use_rslora": True,
            "alpha_pattern": {"v_proj": 32.0},
            "fan_in_fan_out": False,
        }, f)

    lora = LoRA.from_directory(model, str(adir))
    assert key_q in lora.target_modules and key_v in lora.target_modules
    # rslora scaling: q_proj -> 8 / sqrt(4) = 4.0; v_proj -> 32 / sqrt(16) = 8.0
    assert torch.allclose(mq.lora_b_tensors[lora].float(), torch.full((4, n), 4e-3, device = device), rtol = 2e-2)
    assert torch.allclose(mv.lora_b_tensors[lora].float(), torch.full((16, n), 8e-3, device = device), rtol = 2e-2)
    lora.unload()
    assert not mq.lora_a_tensors and not mv.lora_a_tensors


@torch.inference_mode()
def test_use_lora_toggle_without_graph_invalidation(tmp_path, device):
    """Per-pass use_lora=False/True toggle on Linear, BC_GatedMLP, and BC_GatedDeltaNetSplit.

    Verifies that:
    - use_lora=False produces bit-exact base outputs while an adapter remains attached,
    - use_lora=True applies the attached adapter,
    - alternating use_lora=True and use_lora=False keeps both graphs captured independently
      (including BC_GatedDeltaNetSplit when qkv_proj LoRA changes conv_fused between the two)."""
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.mlp import GatedMLP, MAX_BSZN

    # 1. Linear.forward respects params["use_lora"]
    k, n, r = 256, 256, 8
    lin = build(tmp_path / "lin", device, k, n, seed = 71)
    gen = generator(72)
    a, b = adapter(k, n, r, gen, device)
    x = (torch.randn((1, 2, k), generator = gen) * 0.5).half().to(device)
    y_base = lin.forward(x, {}, out_dtype = torch.float)
    owner = object()
    lin.lora_a_tensors[owner], lin.lora_b_tensors[owner] = a, b
    y_on = lin.forward(x, {"use_lora": True}, out_dtype = torch.float)
    y_off = lin.forward(x, {"use_lora": False}, out_dtype = torch.float)
    assert torch.equal(y_off, y_base)
    assert not torch.equal(y_on, y_base)
    assert rel_max_err((y_on - y_base).view(-1, n), delta_ref(x, a, b)) <= 2e-2

    # 2. BC_GatedMLP alternating use_lora=True / use_lora=False
    gate = build(tmp_path / "g", device, k, n, seed = 73)
    up = build(tmp_path / "u", device, k, n, seed = 74)
    down = build(tmp_path / "d", device, n, k, seed = 75)
    guh = torch.empty((2, MAX_BSZN, k), dtype = torch.half, device = device)
    gu = torch.empty((2, MAX_BSZN, n), dtype = torch.half, device = device)
    act_buf = torch.empty((1, MAX_BSZN, n), dtype = torch.half, device = device)
    down_xh = torch.empty((1, MAX_BSZN, n), dtype = torch.half, device = device)
    bc_mlp = ext.BC_GatedMLP(
        guh, gu, act_buf, down_xh, None, None, None, 0.0, False, False,
        True, False, False, gate.inner.bc, up.inner.bc, down.inner.bc, 0.0,
    )
    xm = (torch.randn((1, 1, k), generator = gen) * 0.5).half().to(device)
    ym_base = torch.empty((1, 1, k), dtype = torch.float, device = device)
    for _ in range(3):
        bc_mlp.run_bszN(xm, ym_base)

    ag, bg = adapter(k, n, r, gen, device)
    ad, bd = adapter(n, k, r, gen, device)
    gate.inner.bc.set_lora(ag, bg)
    down.inner.bc.set_lora(ad, bd)

    ym_on_ref = torch.empty_like(ym_base)
    for _ in range(3):
        bc_mlp.run_bszN(xm, ym_on_ref, True)
    assert not torch.allclose(ym_on_ref, ym_base, atol = 1e-4)

    ym_tmp = torch.empty_like(ym_base)
    for _ in range(4):
        bc_mlp.run_bszN(xm, ym_tmp, False)
        assert torch.equal(ym_tmp, ym_base), "BC_GatedMLP use_lora=False drifted from base"
        bc_mlp.run_bszN(xm, ym_tmp, True)
        assert torch.equal(ym_tmp, ym_on_ref), "BC_GatedMLP use_lora=True drifted after toggle"

    # 3. BC_GatedDeltaNetSplit alternating use_lora=True / use_lora=False (incl. qkv_proj & o_proj)
    hs, nk, nv, kd, vd = 256, 2, 2, 128, 128
    qkv_dim = nk * kd * 2 + nv * vd
    v_dim = nv * vd
    qkv_m = build(tmp_path / "gdn_qkv", device, hs, qkv_dim, seed = 81)
    z_m = build(tmp_path / "gdn_z", device, hs, v_dim, seed = 82)
    o_m = build(tmp_path / "gdn_o", device, v_dim, hs, seed = 83)
    w_b = (torch.randn(nv, hs, generator = gen) * 0.05).half().to(device)
    w_a = (torch.randn(nv, hs, generator = gen) * 0.05).half().to(device)
    b_bc = ext.BC_LinearFP16(w_b.T.contiguous(), None)
    a_bc = ext.BC_LinearFP16(w_a.T.contiguous(), None)
    ba_wt = torch.cat([w_b, w_a], dim = 0).contiguous()
    norm_bc = ext.BC_GatedRMSNorm(torch.ones(vd, dtype = torch.float, device = device), 1e-6, 0.0, 1)
    bc_gdn = ext.BC_GatedDeltaNetSplit(
        qkv_m.inner.bc, z_m.inner.bc, o_m.inner.bc, ba_wt, None, b_bc, a_bc,
        torch.zeros((nv,), dtype = torch.bfloat16, device = device),
        torch.zeros((nv,), dtype = torch.float, device = device),
        nk, nv, kd, vd,
        torch.randn((qkv_dim, 4), generator = gen).bfloat16().to(device) * 0.1,
        None, norm_bc, 1.0,
    )
    bsz, seq = 1, 1
    bc_gdn.configure_slot(
        bsz, seq, False,
        torch.empty((bsz, seq, qkv_dim), dtype = torch.float, device = device),
        torch.empty((bsz, seq, nv, vd), dtype = torch.float, device = device),
        torch.empty((bsz, seq, 2 * nv), dtype = torch.float, device = device),
        torch.empty((bsz, seq, nv), dtype = torch.bfloat16, device = device),
        torch.empty((bsz, seq, nv), dtype = torch.float, device = device),
        torch.empty((bsz, qkv_dim, seq), dtype = torch.bfloat16, device = device),
        torch.empty((bsz, seq, qkv_dim), dtype = torch.bfloat16, device = device),
        torch.empty((bsz, seq, nv, vd), dtype = torch.bfloat16, device = device),
        torch.empty((bsz, seq, v_dim), dtype = torch.half, device = device),
        torch.empty((bsz * seq, hs), dtype = torch.half, device = device),
        torch.empty((bsz * seq, hs), dtype = torch.half, device = device),
        torch.empty((bsz * seq, v_dim), dtype = torch.half, device = device),
    )
    xg = (torch.randn((bsz, seq, hs), generator = gen) * 0.5).half().to(device)
    conv0 = torch.zeros((1, qkv_dim, 4), dtype = torch.bfloat16, device = device)
    rec0 = torch.zeros((1, 1, nv, kd, vd), dtype = torch.float, device = device)
    slots = torch.zeros((1,), dtype = torch.int32, device = device)

    yg_base = torch.empty((bsz, seq, hs), dtype = torch.float, device = device)
    for _ in range(3):
        c, rs = conv0.clone(), rec0.clone()
        bc_gdn.run_bszN(xg, yg_base, c, rs, slots, slots, False, None)

    aqkv, bqkv = adapter(hs, qkv_dim, r, gen, device)
    ao, bo = adapter(v_dim, hs, r, gen, device)
    ab, bb = adapter(hs, nv, r, gen, device)
    qkv_m.inner.bc.set_lora(aqkv, bqkv)
    o_m.inner.bc.set_lora(ao, bo)
    b_bc.set_lora(ab, bb)

    yg_on_ref = torch.empty_like(yg_base)
    for _ in range(3):
        c, rs = conv0.clone(), rec0.clone()
        bc_gdn.run_bszN(xg, yg_on_ref, c, rs, slots, slots, False, None, True)
    assert not torch.allclose(yg_on_ref, yg_base, atol = 1e-4)

    yg_tmp = torch.empty_like(yg_base)
    for _ in range(4):
        c, rs = conv0.clone(), rec0.clone()
        bc_gdn.run_bszN(xg, yg_tmp, c, rs, slots, slots, False, None, False)
        assert torch.equal(yg_tmp, yg_base), "BC_GatedDeltaNetSplit use_lora=False drifted from base"
        c, rs = conv0.clone(), rec0.clone()
        bc_gdn.run_bszN(xg, yg_tmp, c, rs, slots, slots, False, None, True)
        assert torch.equal(yg_tmp, yg_on_ref), "BC_GatedDeltaNetSplit use_lora=True drifted after toggle"


@pytest.mark.parametrize("r", [16, 64, 128, 192])
@pytest.mark.parametrize("out_fp32", [False, True])
@torch.inference_mode()
def test_fused_mma_varying_rows_and_graph_patching(tmp_path, device, r, out_fp32):
    """Exercise single-launch lora_fused_mma_kernel across ranks > 32, > 128, mixed scalar/fused
    row sequences on the same BC_LoRA, and captured CUDA-graph replay with changing x/y pointers."""
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.mlp import MAX_BSZN

    k, n = 1024, 512
    module = build(tmp_path / "lin", device, k, n, seed = 91 + r)
    bc = module.inner.bc
    gen = generator(97 + r + int(out_fp32))
    a, b = adapter(k, n, r, gen, device, std = 0.03)
    bc.set_lora(a, b)

    # Interleave scalar (m <= 8 when r <= 32) and fused (m > 8 or r > 32) on the same BC_LoRA
    # to verify disjoint scratch & sense-reversing dirty-range clearing across varying m
    for m in [32, 1, 16, 32, 4, 17, 128, 7, 32]:
        x = (torch.randn((1, m, k), generator = gen) * 0.5).half().to(device)
        y0 = (torch.randn((1, m, n), generator = gen) * 0.5).to(device = device, dtype = torch.float if out_fp32 else torch.half)
        y = y0.clone()
        bc.run_lora(x, y)
        y_rep = y0.clone()
        bc.run_lora(x, y_rep)
        assert torch.equal(y, y_rep), f"non-deterministic fused LoRA output for r={r} m={m} out_fp32={out_fp32}"
        ref = y0.float().view(-1, n) + delta_ref(x, a, b)
        assert rel_max_err(y.view(-1, n), ref) <= 5e-3, f"r={r} m={m} out_fp32={out_fp32}"

    # Verify captured CUDA-graph pointer patching (GP_lora_x & GP_lora_y on the single fused node)
    # when distinct x and y buffers are passed on successive replays at m=16
    if r == 64 and not out_fp32:
        gate = build(tmp_path / "g", device, k, n, seed = 101)
        up = build(tmp_path / "u", device, k, n, seed = 102)
        down = build(tmp_path / "d", device, n, k, seed = 103)
        guh = torch.empty((2, MAX_BSZN, k), dtype = torch.half, device = device)
        gu = torch.empty((2, MAX_BSZN, n), dtype = torch.half, device = device)
        act_buf = torch.empty((1, MAX_BSZN, n), dtype = torch.half, device = device)
        down_xh = torch.empty((1, MAX_BSZN, n), dtype = torch.half, device = device)
        bc_mlp = ext.BC_GatedMLP(
            guh, gu, act_buf, down_xh, None, None, None, 0.0, False, False,
            True, False, False, gate.inner.bc, up.inner.bc, down.inner.bc, 0.0,
        )
        ag, bg = adapter(k, n, r, gen, device, std = 0.02)
        ad, bd = adapter(n, k, r, gen, device, std = 0.02)
        gate.inner.bc.set_lora(ag, bg)
        down.inner.bc.set_lora(ad, bd)

        m = 16
        # Warmup + capture + replay on buffer set 1, then replay on distinct buffer set 2
        x1 = (torch.randn((1, m, k), generator = gen) * 0.5).half().to(device)
        x2 = (torch.randn((1, m, k), generator = gen) * 0.5).half().to(device)
        y1 = torch.empty((1, m, k), dtype = torch.float, device = device)
        y2 = torch.empty((1, m, k), dtype = torch.float, device = device)
        y2_ref = torch.empty((1, m, k), dtype = torch.float, device = device)

        # Compute reference on x2 eagerly via base + LoRA by running warmup on x2 first
        bc_mlp.run_bszN(x2, y2_ref, True)   # eager warmup run (captures on 2nd run)
        bc_mlp.run_bszN(x1, y1, True)       # capture run on (x1, y1)
        bc_mlp.run_bszN(x1, y1, True)       # replay 1 on (x1, y1)
        bc_mlp.run_bszN(x2, y2, True)       # replay 2 patched to (x2, y2)!
        assert rel_max_err(y2.view(-1, k), y2_ref.view(-1, k)) <= 5e-3, "Fused LoRA graph pointer patching mismatch"
        assert not torch.allclose(y1, y2, atol = 1e-3), "Patched replay reused stale x1/y1 buffer"
