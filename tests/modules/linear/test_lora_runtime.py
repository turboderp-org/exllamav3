"""
Runtime LoRA correctness tests (Python path, PEFT loading, and fused-path guards):
- Linear.apply_lora with PEFT [r, in] orientation, addmm_ fast path, and padded/trimmed widths
- LoRA loader: rank_pattern, alpha_pattern, per-module use_rslora, fp32 pre-scaling, and
  VL/text-only .layers. prefix fallback
- Fused/graph dispatch guards across all decoder modules (Attention, SlidingAttention, MLP,
  GatedMLP, GatedDeltaNet, BlockSparseMLP, Mamba2, MLAttention, SharedKVAttention,
  DSV4Attention/DSV4Compressor, PLELayer, SparseHead)
"""

import ast
import json
import os
import re
from types import SimpleNamespace

import pytest
import torch

from exllamav3.model.lora import LoRA
from exllamav3.modules import Linear
from exllamav3.modules.linear import has_runtime_lora, runtime_lora_epoch, bump_runtime_lora_epoch

from testlib.checkpoint import module_config
from testlib.exl3 import checkpoint_tensors, generator

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
KEY = "model.layers.0.self_attn.q_proj"


def _src(*parts: str) -> str:
    with open(os.path.join(REPO_ROOT, *parts), encoding = "utf8") as f:
        return f.read()


def _class_src(src: str, cls_name: str) -> str:
    m = re.search(rf"^class {cls_name}\b", src, re.M)
    assert m, f"class {cls_name} not found"
    tail = src[m.start():]
    nxt = re.search(r"^\nclass ", tail, re.M)
    return tail[:nxt.start()] if nxt else tail


def _rel_max_err(got, ref) -> float:
    return ((got.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-6)).item()


@torch.inference_mode()
def test_apply_lora_trimmed_output_and_padded_input(tmp_path, device):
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

    owner = object()
    module.lora_a_tensors[owner], module.lora_b_tensors[owner] = a, b
    y_lora_h = module.forward(x_unpadded, {}, out_dtype = torch.half)
    y_lora_f = module.forward(x_unpadded, {}, out_dtype = torch.float)
    ref = (x_unpadded.float().view(-1, k_real) @ a.float()[:, :k_real].T @ b.float())[:, :n_real]
    assert _rel_max_err(y_lora_h.view(-1, n_real), y_base_h.view(-1, n_real).float() + ref) <= 2e-2
    assert _rel_max_err((y_lora_f - y_base_f).view(-1, n_real), ref) <= 2e-2

    z = torch.zeros(3, n_real, dtype = torch.half, device = device)
    module.apply_lora(x_unpadded, z)
    assert _rel_max_err(z, ref) <= 2e-2


@torch.inference_mode()
def test_lora_key_matching_and_rank_alpha_patterns(tmp_path, device):
    from safetensors.torch import save_file

    k, n = 256, 256
    key_q = "model.language_model.layers.0.self_attn.q_proj"
    key_v = "model.language_model.layers.0.self_attn.v_proj"
    tq = checkpoint_tensors(key_q, k, n, 4, generator(61), codebook = "mul1")
    tv = checkpoint_tensors(key_v, k, n, 4, generator(62), codebook = "mul1")
    cfg = module_config({**tq, **tv}, tmp_path / "m", no_reconstruct = True)
    mq = Linear(cfg, key_q, k, n)
    mv = Linear(cfg, key_v, k, n)
    mq.load(device)
    mv.load(device)

    class DummyModel:
        def __init__(self, mods):
            self._mods = mods
            self.modules_dict = None
        def __iter__(self):
            return iter(self._mods)

    model = DummyModel([mq, mv])
    adir = tmp_path / "adapter"
    adir.mkdir()
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones((4, k), dtype = torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones((n, 4), dtype = torch.bfloat16) * 1e-3,
        "base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight": torch.ones((16, k), dtype = torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight": torch.ones((n, 16), dtype = torch.bfloat16) * 1e-3,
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

    e0 = runtime_lora_epoch()
    lora = LoRA.from_directory(model, str(adir))
    assert runtime_lora_epoch() == e0 + 1
    assert key_q in lora.target_modules and key_v in lora.target_modules
    assert torch.allclose(mq.lora_b_tensors[lora].float(), torch.full((4, n), 4e-3, device = device), rtol = 2e-2)
    assert torch.allclose(mv.lora_b_tensors[lora].float(), torch.full((16, n), 8e-3, device = device), rtol = 2e-2)
    lora.unload()
    assert runtime_lora_epoch() == e0 + 2
    assert not mq.lora_a_tensors and not mv.lora_a_tensors


def test_has_runtime_lora_and_epoch():
    class Stub:
        def __init__(self, loaded: bool):
            self.lora_a_tensors = {object(): object()} if loaded else {}

    assert not has_runtime_lora()
    assert not has_runtime_lora(None, Stub(False))
    assert has_runtime_lora(None, Stub(True))
    e = runtime_lora_epoch()
    bump_runtime_lora_epoch()
    assert runtime_lora_epoch() == e + 1


def test_all_fused_modules_have_lora_guards():
    checks = [
        ("attn.py", "Attention", "_lora_bc"),
        ("sliding_attn.py", "SlidingAttention", "_lora_bc"),
        ("mlp.py", "MLP", "_lora_bc"),
        ("mlp.py", "GatedMLP", "_lora_bc"),
        ("gated_delta_net.py", "GatedDeltaNet", "_lora_bc"),
        ("block_sparse_mlp.py", "BlockSparseMLP", "_experts_lora"),
        ("mamba2.py", "Mamba2", "_lora_any"),
        ("mla_attn.py", "MLAttention", "_lora_any"),
        ("shared_kv_attn.py", "SharedKVAttention", "_lora_any"),
        ("dsv4.py", "DSV4Attention", "_lora_any"),
        ("dsv4.py", "DSV4Compressor", "_lora_any"),
        ("ple.py", "PLELayer", "_lora_any"),
    ]
    for fname, cls_name, attr in checks:
        cls = _class_src(_src("exllamav3", "modules", fname), cls_name)
        assert f"self.{attr}" in cls, f"{fname}:{cls_name} missing {attr} LoRA guard"
        assert "lora_epoch.value" in cls, f"{fname}:{cls_name} missing lora_epoch caching"

    mla = _class_src(_src("exllamav3", "modules", "mla_attn.py"), "MLAttention")
    mla_tree = ast.parse(mla)
    bc_mla_step = next(
        n for n in mla_tree.body[0].body if isinstance(n, ast.FunctionDef) and n.name == "bc_mla_step"
    )
    assert "self._lora_any and params.get('use_lora', True)" in ast.unparse(bc_mla_step)
    assert any(
        isinstance(s, ast.If)
        and "self._lora_any and params.get('use_lora', True)" in ast.unparse(s.test)
        and len(s.body) == 1
        and isinstance(s.body[0], ast.Return)
        and isinstance(s.body[0].value, ast.Constant)
        and s.body[0].value.value is None
        for s in bc_mla_step.body
    )
    sh = _class_src(_src("exllamav3", "modules", "sparse_head.py"), "SparseHead")
    assert "self.linear.lora_a_tensors" in sh


@pytest.mark.parametrize("bsz,q_len", [(1, 1), (2, 3)])
@pytest.mark.parametrize("fuse_qg,fuse_kv", [(True, True), (True, False), (False, True)])
def test_sliding_attention_padded_mgemm_lora(bsz, q_len, fuse_qg, fuse_kv):
    tree = ast.parse(_src("exllamav3", "modules", "sliding_attn.py"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SlidingAttention")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "project_qkv")
    finish = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "finish_qkv")
    dim, padded, width = 6, 8, 4
    torch.manual_seed(17)
    x = torch.randn(bsz, q_len, dim, dtype = torch.float16)

    class Projection:
        in_features = padded
        def __init__(self):
            self.a = torch.randn(2, dim, dtype = torch.float16)
            self.b = torch.randn(2, width, dtype = torch.float16)
        def apply_lora(self, inputs, output):
            output.add_((inputs @ self.a.T) @ self.b)
        def forward(self, inputs, params):
            return ((inputs[..., :dim] @ self.a.T) @ self.b).reshape(bsz, q_len, width)

    def mgemm(inputs, ptrs, output, *args):
        assert inputs.shape == (1, bsz * q_len, padded)
        assert torch.count_nonzero(inputs[..., dim:]) == 0
        output.zero_()

    ns = {"torch": torch, "ext": SimpleNamespace(exl3_mgemm = mgemm)}
    exec(compile(ast.Module(body = [method, finish], type_ignores = []), "sliding_attn.py", "exec"), ns)
    multi = SimpleNamespace(ptrs_trellis = None, ptrs_suh = None, ptrs_svh = None, K = 4, mcg = False, mul1 = False)
    layer = SimpleNamespace(
        q_proj = Projection(), g_proj = Projection(), k_proj = Projection(), v_proj = Projection(),
        multi_qg = multi if fuse_qg else None, multi_kv = multi if fuse_kv else None,
        multi_qkv = multi,
        _lora_qkvg = True, _lora_qg = True, _lora_kv = True,
        num_q_heads = 1, num_kv_heads = 1, head_dim = width, v_norm = None, k_conv = None,
        prealloc_qgh_1 = torch.empty(2, 1, padded, dtype = torch.float16),
        prealloc_kvh_1 = torch.empty(2, 1, padded, dtype = torch.float16),
        prealloc_qg_1 = torch.empty(2, 1, width, dtype = torch.float16),
        prealloc_kv_1 = torch.empty(2, 1, width, dtype = torch.float16),
    )
    layer.finish_qkv = lambda *args: ns["finish_qkv"](layer, *args)
    actual = ns["project_qkv"](layer, x, {})
    for result, proj in zip(actual, [layer.q_proj, layer.k_proj, layer.v_proj, layer.g_proj]):
        torch.testing.assert_close(result.reshape(bsz, q_len, width), proj.forward(x, {}))


@pytest.mark.nogpu
def test_lora_suffix_fallback_rejects_non_text_towers(tmp_path):
    """The .layers. fallback bridges model.layers.* <-> model.language_model.layers.*,
    and must never attach vision/audio/MTP tower adapters to language-model layers."""
    from safetensors.torch import save_file

    k, n, r = 16, 16, 4
    key_q = "model.language_model.layers.0.self_attn.q_proj"
    key_v = "model.language_model.layers.0.self_attn.v_proj"
    mq = Linear(None, key_q, k, n)
    mv = Linear(None, key_v, k, n)
    mq.device = torch.device("cpu")
    mv.device = torch.device("cpu")

    class DummyModel:
        def __init__(self, mods):
            self._mods = mods
            self.modules_dict = None
        def __iter__(self):
            return iter(self._mods)

    model = DummyModel([mq, mv])
    adir = tmp_path / "adapter_vl"
    adir.mkdir()
    save_file({
        # Valid text-only key -> should match model.language_model.layers.0.self_attn.q_proj
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones((r, k), dtype = torch.float16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones((n, r), dtype = torch.float16) * 2.0,
        # Vision / audio / MTP keys with ".layers." -> must be skipped, never attached to LM
        "base_model.model.model.vision_tower.encoder.layers.0.self_attn.v_proj.lora_A.weight": torch.ones((r, k), dtype = torch.float16),
        "base_model.model.model.vision_tower.encoder.layers.0.self_attn.v_proj.lora_B.weight": torch.ones((n, r), dtype = torch.float16),
        "base_model.model.visual.layers.0.self_attn.v_proj.lora_A.weight": torch.ones((r, k), dtype = torch.float16),
        "base_model.model.visual.layers.0.self_attn.v_proj.lora_B.weight": torch.ones((n, r), dtype = torch.float16),
        "base_model.model.model.audio_tower.layers.0.self_attn.v_proj.lora_A.weight": torch.ones((r, k), dtype = torch.float16),
        "base_model.model.model.audio_tower.layers.0.self_attn.v_proj.lora_B.weight": torch.ones((n, r), dtype = torch.float16),
    }, str(adir / "adapter_model.safetensors"))
    with open(adir / "adapter_config.json", "w", encoding = "utf8") as f:
        json.dump({"peft_type": "LORA", "r": r, "lora_alpha": float(r), "fan_in_fan_out": False}, f)

    lora = LoRA.from_directory(model, str(adir))
    try:
        assert key_q in lora.target_modules
        assert key_v not in lora.target_modules
        assert mq.lora_a_tensors and not mv.lora_a_tensors
    finally:
        lora.unload()


@pytest.mark.nogpu
def test_block_sparse_mlp_router_lora():
    """A runtime LoRA on BlockSparseMLP.routing_gate folds into a temporary RoutingCFG,
    bypasses bc_routable, feeds the updated gate_tensor to routing_fn, and clears immediately
    when the LoRA epoch bumps on unload."""
    import weakref
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
    from exllamav3.modules.block_sparse_mlp_routing import RoutingCFG

    H, E, r = 8, 4, 2
    torch.manual_seed(41)
    base_gate = torch.randn(H, E, dtype = torch.float16)
    a = torch.randn(r, H, dtype = torch.float16)
    b = torch.randn(r, E, dtype = torch.float16)
    perm = [2, 0, 3, 1]

    rg = Linear(None, "model.layers.0.mlp.gate", H, E)
    owner = object()
    rg.lora_a_tensors[owner] = a
    rg.lora_b_tensors[owner] = b

    rcfg = RoutingCFG(
        gate_tensor = base_gate,
        gate_tensor_t = base_gate.T.contiguous(),
        num_experts = E,
        num_experts_per_tok = 1,
        router_logits_bsz1 = torch.empty((1, E), dtype = torch.float16),
        routing_weights_bsz1 = torch.empty((1, 1), dtype = torch.float16),
        selected_experts_bsz1 = torch.empty((1, 1), dtype = torch.long),
        e_score_correction_bias = None,
        e_score_bias_h = None,
        routed_scaling_factor = None,
        n_group = None,
        topk_group = None,
        per_expert_scale = None,
    )

    seen_cfgs = []
    routed_bc_called = []

    def routing_fn(bsz, cfg, z, params):
        seen_cfgs.append(cfg)
        return torch.zeros(bsz, 1, dtype = torch.long), torch.ones(bsz, 1, dtype = torch.float16)

    layer = BlockSparseMLP.__new__(BlockSparseMLP)
    layer.alt_residual_channel = False
    layer.hidden_size = H
    layer.expert_size = H
    layer.num_experts = E
    layer.num_experts_per_tok = 1
    layer.intermediate_size = 0
    layer.num_local_experts = 0
    layer.gates = []
    layer.ups = []
    layer.downs = []
    layer.routing_gate = rg
    layer.routing_cfg = rcfg
    layer.routing_fn = routing_fn
    layer.routing_device = None
    layer.router_pre_norm = None
    layer.routed_pre_norm = None
    layer.routed_post_norm = None
    layer.latent_in = None
    layer.latent_out = None
    layer.shared_experts = None
    layer.shared_experts_post_norm = None
    layer.shared_gate = None
    layer.bc = SimpleNamespace(run_bszN_routed = lambda *args: routed_bc_called.append(args))
    layer.bc_sh_exp = False
    layer.bc_routable = True
    layer.cpu_offload = False
    layer.cpu_split_first = None
    layer.tp_reduce = False
    layer._split_perm = perm
    layer._lora_epoch = -1
    layer._experts_lora = False
    layer._sh_fused_lora = False
    layer._shared_gate_lora = False
    layer._router_lora_cfg = None
    layer._lora_hook_registered = False

    BlockSparseMLP.forward(layer, torch.ones(1, 1, H, dtype = torch.float16), {})
    assert not routed_bc_called, "bc_routable must be bypassed while router LoRA is attached"
    assert len(seen_cfgs) == 1
    eff_cfg = seen_cfgs[0]
    assert eff_cfg is not rcfg
    assert eff_cfg.gate_tensor_t is None and eff_cfg.gate_i8 is None and eff_cfg.gate_tensor_f32 is None
    expected_delta = (a.float().T @ b.float())[:, torch.tensor(perm)]
    torch.testing.assert_close(
        eff_cfg.gate_tensor.float(),
        (base_gate.float() + expected_delta).half().float(),
        atol = 1e-2, rtol = 1e-2,
    )

    # Detach and bump epoch: cached _router_lora_cfg must be released immediately without another forward
    gate_ref = weakref.ref(eff_cfg.gate_tensor)
    del seen_cfgs, eff_cfg
    rg.lora_a_tensors.pop(owner)
    rg.lora_b_tensors.pop(owner)
    bump_runtime_lora_epoch()
    assert layer._router_lora_cfg is None
    assert gate_ref() is None


@torch.inference_mode()
def test_mla_lora_bypasses_bc_mla_and_matches_prefill(tmp_path, device):
    """Real GPU EXL3 MLAttention (bc_mla decode graph): attaching a runtime LoRA to q_proj/o_proj
    must bypass bc_mla_step so cached single-token decode matches whole-sequence prefill, and
    unloading must restore the exact base output."""
    from exllamav3.constants import PAGE_SIZE
    import exllamav3.modules.attention_fn.bc_mla as bcm
    from testlib.compare import rel_err
    from testlib.mla import KEY as MLA_KEY, load_mla, make_cache, run_module

    H, hidden, kv_lora, nope, rope_dim, v_head = 16, 1024, 512, 128, 64, 128
    g = generator(71)
    t = {}
    for name, k, n in (
        ("q_proj", hidden, H * (nope + rope_dim)),
        ("kv_a_proj_with_mqa", hidden, kv_lora + rope_dim),
        ("o_proj", H * v_head, hidden),
    ):
        n_pad = (n + 127) // 128 * 128
        t.update(checkpoint_tensors(f"{MLA_KEY}.{name}", k, n_pad, 4, g, codebook = "mul1"))
    t[f"{MLA_KEY}.kv_a_layernorm.weight"] = (torch.randn(kv_lora, generator = g) * 0.1 + 1).half()
    t[f"{MLA_KEY}.kv_b_proj.weight"] = (torch.randn(H * (nope + v_head), kv_lora, generator = g) * 0.085).half()

    module = load_mla(t, tmp_path, device, H = H, hidden = hidden, kv_lora = kv_lora,
                      nope = nope, rope_dim = rope_dim, v_head = v_head, nope_only = True)
    assert module.q_proj.quant_type == "exl3"

    bsz, S = 1, 24
    x = (torch.randn((bsz, S, hidden), generator = g) * 0.03).half().to(device)
    bt = torch.arange(2, dtype = torch.int32, device = device).view(1, 2)

    base_dec = run_module(module, x, make_cache(module, 2 * PAGE_SIZE), bt, chunk = 1)
    if bcm.bc_attn_enable:
        assert any(bool(v) for v in module.dispatch_cache.values()), "bc_mla decode graph did not activate on base"

    owner = object()
    r = 8
    for proj in (module.q_proj, module.o_proj):
        proj.lora_a_tensors[owner] = (torch.randn((r, proj.in_features), generator = g) * 0.25).half().to(device)
        proj.lora_b_tensors[owner] = (torch.randn((r, proj.out_features), generator = g) * 0.25).half().to(device)
    bump_runtime_lora_epoch()
    try:
        lora_prefill = run_module(module, x, make_cache(module, 2 * PAGE_SIZE), bt, chunk = S)
        lora_dec = run_module(module, x, make_cache(module, 2 * PAGE_SIZE), bt, chunk = 1)
        assert rel_err(lora_prefill, base_dec) > 0.05, "LoRA had no material effect on MLAttention"
        assert rel_err(lora_dec, lora_prefill) < 2e-2, \
            f"MLAttention cached decode diverged from prefill with LoRA: rel_err={rel_err(lora_dec, lora_prefill):.3e}"
    finally:
        for proj in (module.q_proj, module.o_proj):
            proj.lora_a_tensors.pop(owner, None)
            proj.lora_b_tensors.pop(owner, None)
        bump_runtime_lora_epoch()

    unloaded_dec = run_module(module, x, make_cache(module, 2 * PAGE_SIZE), bt, chunk = 1)
    assert (unloaded_dec - base_dec).abs().max().item() == 0.0


@torch.inference_mode()
def test_mamba2_lora_bypasses_bc_mamba2_and_matches_stateless(tmp_path, device):
    """Real GPU EXL3 Mamba2 (BC_Mamba2 decode graph): attaching a runtime LoRA to in_proj/o_proj
    must bypass BC_Mamba2 so token-by-token cached decode matches whole-sequence forward, and
    unloading must restore the exact base output."""
    from exllamav3.modules.gated_delta_net import GDNLayerState
    from exllamav3.modules.mamba2 import Mamba2
    from testlib.compare import rel_err

    mkey = "model.layers.0.mixer"
    hidden, nh, hd, ng, sdim, cks = 256, 8, 32, 2, 32, 4
    v_dim = nh * hd
    fdim_qkv = v_dim + 2 * ng * sdim
    proj_dim = v_dim + fdim_qkv + nh
    proj_pad = (proj_dim + 127) // 128 * 128

    g = generator(73)
    t = {}
    t.update(checkpoint_tensors(f"{mkey}.in_proj", hidden, proj_pad, 4, g, codebook = "mul1"))
    t.update(checkpoint_tensors(f"{mkey}.out_proj", v_dim, hidden, 4, g, codebook = "mul1"))
    t[f"{mkey}.norm.weight"] = (torch.randn(v_dim, generator = g) * 0.1 + 1.0).float()
    t[f"{mkey}.conv1d.weight"] = (torch.randn((fdim_qkv, 1, cks), generator = g) * 0.1).bfloat16()
    t[f"{mkey}.conv1d.bias"] = (torch.randn(fdim_qkv, generator = g) * 0.05).bfloat16()
    t[f"{mkey}.A_log"] = (torch.randn(nh, generator = g) * 0.2 - 1.0).float()
    t[f"{mkey}.dt_bias"] = (torch.randn(nh, generator = g) * 0.1).float()
    t[f"{mkey}.D"] = (torch.randn(nh, generator = g) * 0.1 + 1.0).float()

    cfg = module_config(t, tmp_path)
    module = Mamba2(cfg, mkey, 0, hidden, nh, hd, ng, sdim, 1e-5, cks)
    module.load(device)
    assert module.bc is not None, "BC_Mamba2 did not initialize on EXL3 Mamba2"

    def run_cached_tokens(x_seq):
        rsl = GDNLayerState(module, max_batch_size = 1, max_history = 0, cache_id = 0, state_dtype = torch.float)
        rsl.alloc(device)
        rsl.conv_state.zero_()
        rsl.recurrent_state.zero_()
        cache_stub = SimpleNamespace(get_recurrent_layer = lambda _li: rsl)
        rs = SimpleNamespace(exported = False, cache = cache_stub, slot = 0)
        slots = torch.zeros((1,), dtype = torch.int32, device = device)
        outs = []
        for s in range(x_seq.shape[1]):
            params = {
                "recurrent_states": [rs],
                "recurrent_slots": slots,
                "recurrent_slots_scan": slots,
            }
            outs.append(module.forward(x_seq[:, s:s + 1, :], params))
        return torch.cat(outs, dim = 1)

    x = (torch.randn((1, 16, hidden), generator = g) * 0.05).half().to(device)
    base_dec = run_cached_tokens(x)

    owner = object()
    r = 8
    for proj in (module.in_proj, module.o_proj):
        proj.lora_a_tensors[owner] = (torch.randn((r, proj.in_features), generator = g) * 0.2).half().to(device)
        proj.lora_b_tensors[owner] = (torch.randn((r, proj.out_features), generator = g) * 0.2).half().to(device)
    bump_runtime_lora_epoch()
    try:
        lora_nc = module.forward(x, {})
        lora_dec = run_cached_tokens(x)
        assert rel_err(lora_nc, base_dec) > 0.05, "LoRA had no material effect on Mamba2"
        assert rel_err(lora_dec, lora_nc) < 2e-2, \
            f"Mamba2 cached decode diverged from stateless forward with LoRA: rel_err={rel_err(lora_dec, lora_nc):.3e}"
    finally:
        for proj in (module.in_proj, module.o_proj):
            proj.lora_a_tensors.pop(owner, None)
            proj.lora_b_tensors.pop(owner, None)
        bump_runtime_lora_epoch()

    unloaded_dec = run_cached_tokens(x)
    assert (unloaded_dec - base_dec).abs().max().item() == 0.0


@torch.inference_mode()
def test_dsv4_lora_bypasses_bc_and_fans_and_matches_nc(tmp_path, device):
    """Real GPU tiny DeepSeek-V4 model (DSV4Attention + DSV4Compressor, bc_dsa / x_fan / q_fan /
    compressor bc): attaching runtime LoRAs to attention and compressor projections must keep
    cached prefill+decode consistent with stateless flash_attn_nc and restore base on unload."""
    from exllamav3.cache.cache import Cache
    from exllamav3.modules.dsv4 import DSV4Attention
    from testlib.dsv4 import build_tiny_dsv4, fwd_cached, fwd_modules
    from testlib.tiny_models import DSV4_TINY

    def _kl_med(p_logits, q_logits):
        p = torch.nn.functional.log_softmax(p_logits.float(), dim = -1)
        q = torch.nn.functional.log_softmax(q_logits.float(), dim = -1)
        return (p.exp() * (p - q)).sum(dim = -1).median().item()

    _, model = build_tiny_dsv4(tmp_path, seed = 17)
    cache = Cache(model, max_num_tokens = 2048, max_batch_size = 1)
    model.load(str(device))
    try:
        g = generator(79)
        ids = torch.randint(0, DSV4_TINY["vocab_size"], (1, 72), generator = g, dtype = torch.long)
        chunks = [64] + [1] * 8

        def run_cached():
            state = cache.get_new_state()
            try:
                return fwd_cached(model, ids, state, chunks)
            finally:
                state.free()

        base_nc = fwd_modules(model, ids, {"attn_mode": "flash_attn_nc"})[-16:]
        base_dec = run_cached()[-16:]

        # Attach runtime LoRAs to both DSV4Attention projections and DSV4Compressor projections
        owner = object()
        r = 8
        attached = []
        for m in model:
            if isinstance(m, DSV4Attention):
                projs = [m.q_a, m.q_b, m.wo_b]
                if m.compressor is not None:
                    projs += [m.compressor.wkv, m.compressor.wgate]
                for proj in projs:
                    if proj is None:
                        continue
                    proj.lora_a_tensors[owner] = (torch.randn((r, proj.in_features), generator = g) * 0.08).half().to(device)
                    proj.lora_b_tensors[owner] = (torch.randn((r, proj.out_features), generator = g) * 0.08).half().to(device)
                    attached.append(proj)
        assert attached, "no DSV4Attention/DSV4Compressor projections found"
        bump_runtime_lora_epoch()
        try:
            lora_nc = fwd_modules(model, ids, {"attn_mode": "flash_attn_nc"})[-16:]
            lora_dec = run_cached()[-16:]
            effect_kl = _kl_med(lora_nc, base_nc)
            dec_kl = _kl_med(lora_dec, lora_nc)
            assert effect_kl > 5e-3, f"LoRA had no material effect on DSV4 (kl={effect_kl:.3e})"
            assert dec_kl < 1e-3, f"DSV4 cached decode diverged from nc with LoRA (kl={dec_kl:.3e})"
        finally:
            for proj in attached:
                proj.lora_a_tensors.pop(owner, None)
                proj.lora_b_tensors.pop(owner, None)
            bump_runtime_lora_epoch()

        unloaded_dec = run_cached()[-16:]
        assert (unloaded_dec - base_dec).abs().max().item() == 0.0
    finally:
        model.unload()


@torch.inference_mode()
def test_sparse_head_lora_disables_sparse_path(tmp_path, device):
    """Real GPU EXL3 Linear + populated SparseHead: attaching a runtime LoRA must make
    SparseHead.round_flag() return False so full Linear.forward() + apply_lora() runs."""
    k, n, r = 256, 2048, 8
    g = generator(83)
    t = checkpoint_tensors("lm_head", k, n, 4, g, codebook = "mul1")
    module = Linear(module_config(t, tmp_path), "lm_head", k, n)
    module.load(device)
    sh = module.make_sparse_head(64, n, rebuild_interval = 1, min_evidence = 1.0)
    sh.observe(torch.arange(64).repeat(10), 1.0)
    sh.maintain()
    assert sh.ready and sh.round_flag() is True

    x = (torch.randn((4, k), generator = g) * 0.1).half().to(device)
    base_out = module.forward(x, {})

    owner = object()
    module.lora_a_tensors[owner] = (torch.randn((r, k), generator = g) * 0.15).half().to(device)
    module.lora_b_tensors[owner] = (torch.randn((r, n), generator = g) * 0.15).half().to(device)
    try:
        assert sh.round_flag() is False
        lora_out = module.forward(x, {})
        ref = x.float() @ module.lora_a_tensors[owner].float().T @ module.lora_b_tensors[owner].float()
        assert _rel_max_err(lora_out.float() - base_out.float(), ref) <= 2e-2
    finally:
        module.lora_a_tensors.pop(owner, None)
        module.lora_b_tensors.pop(owner, None)

    assert sh.round_flag() is True
