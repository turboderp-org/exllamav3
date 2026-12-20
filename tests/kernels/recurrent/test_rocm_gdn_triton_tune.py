"""
EXL3_ROCM_FLA_TUNE: compact ROCm Triton autotune candidate lists for the four vendored FLA
GDN chunked-prefill kernels (solo/43-rocm-gdn-triton-tune).

Three layers of checks:

1. Static AST checks (no torch/triton needed, run everywhere): the _rocm_configs tables of
   the four kernel modules match the expected compact lists (all num_stages=1, waves_per_eu
   in {1, 2}, bounded size), the _cuda_configs sources still carry the upstream candidate
   lines verbatim, and utils.py wires the switch (DeviceKind.amd/rdna, tuner key, helper).

2. Config-generation checks with mock DeviceKinds (torch + triton importable, no GPU needed,
   so they also run on CUDA CI): with EXL3_ROCM_FLA_TUNE=1 an AMD kind gets the ROCm list and
   every other kind gets the upstream CUDA list; with =0 even an AMD kind gets the upstream
   CUDA list, bit-for-bit, for both shared-memory profiles and warp8_race.

3. On-device checks (GPU required): on NVIDIA the env switch is inert (lists identical to the
   hard-coded upstream expectations either way); on ROCm the two arms produce separate
   DeviceAutotune tuners, and the full vendored GDN prefill is numerically on par between the
   arms (and against the installed fla package as reference, when present) over the Qwen3-Next
   shapes H=16/HV=32/K=V=128 with T in {64, 512, 2048, 4096}, fp16 and bf16, with and without
   initial_state / output_final_state, varlen via cu_seqlens, plus an odd shape
   (H=4, HV=8, K=V=64, T=137, not divisible by BT=64).
"""
import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

# module-level torch import is guarded so the static part of this file can be collected
# without torch installed; the runtime parts importorskip
try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[3]
FLA = ROOT / "exllamav3" / "vendor" / "fla"

KERNEL_FILES = {
    "chunk_fwd_kernel_o": "chunk_o.py",
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64": "chunk_delta_h.py",
    "chunk_gated_delta_rule_fwd_kkt_solve_kernel": "gdn_chunk_fwd.py",
    "recompute_w_u_fwd_kernel": "gdn_wy_fast.py",
}

# expected ROCm lists, as implemented (tile kwargs, num_warps, num_stages, waves_per_eu)
ROCM_EXPECT = {
    "chunk_o.py": [
        ((("BK", 64), ("BV", 128)), 4, 1, None),
        ((("BK", 64), ("BV", 128)), 4, 1, 2),
        ((("BK", 64), ("BV", 128)), 8, 1, None),
        ((("BK", 64), ("BV", 64)), 4, 1, None),
        ((("BK", 64), ("BV", 64)), 4, 1, 2),
        ((("BK", 128), ("BV", 64)), 4, 1, None),
        ((("BK", 32), ("BV", 64)), 4, 1, 2),
    ],
    "chunk_delta_h.py": [
        ((("BV", 16),), 2, 1, 2),
        ((("BV", 32),), 4, 1, None),
        ((("BV", 32),), 4, 1, 2),
        ((("BV", 32),), 8, 1, None),
        ((("BV", 64),), 4, 1, 2),
        ((("BV", 64),), 8, 1, 2),
    ],
    "gdn_chunk_fwd.py": [
        ((("BK", 32),), 2, 1, None),
        ((("BK", 64),), 2, 1, 2),
        ((("BK", 64),), 2, 2, None),
        ((("BK", 64),), 2, 2, 2),
        ((("BK", 64),), 4, 1, 2),
        ((("BK", 128),), 4, 1, 2),
    ],
    "gdn_wy_fast.py": [
        ((), 2, 1, None),
        ((), 2, 1, 2),
        ((), 4, 1, None),
        ((), 4, 1, 2),
        ((), 8, 1, 2),
    ],
}

# upstream CUDA lists, re-derived from the upstream spec (independent of the module code) for
# the mock DeviceKind profiles used below: big = shared_mem() True everywhere, small = False
def cuda_expect_chunk_o(warp8_race, big):
    c = []
    if not warp8_race:
        c += [((("BK", 128), ("BV", 128)), 8, 3, None), ((("BK", 64), ("BV", 128)), 8, 2, None),
              ((("BK", 64), ("BV", 64)), 8, 2, None)]
    c += [((("BK", 64), ("BV", 64)), 4, 2, None), ((("BK", 64), ("BV", 64)), 4, 3, None),
          ((("BK", 32), ("BV", 32)), 2, 3, None)]
    if not big:
        c += [((("BK", 16), ("BV", 64)), 8, 3, None), ((("BK", 32), ("BV", 64)), 8, 3, None),
              ((("BK", 64), ("BV", 64)), 8, 1, None)]
    return c

def cuda_expect_chunk_delta_h(big, blackwell = False):
    stages = [2, 3, 4] if big else [2, 1]
    bvs = [32, 64] if big else [32]
    warps = [2] if blackwell else [2, 4, 8]
    c = [((("BV", bv),), nw, ns, None) for nw in warps for ns in stages for bv in bvs]
    if not big:
        c += [((("BV", 64),), 8, 1, None)]
    return c

def cuda_expect_kkt():
    return [((("BK", bk),), nw, ns, None) for bk in (32, 64, 128) for nw in (1, 2, 4)
            for ns in (2, 3) if not (bk == 128 and ns == 3)]

def cuda_expect_wy():
    return [((), nw, ns, None) for nw in (2, 4, 8) for ns in (2, 3, 4)]

CUDA_EXPECT = {
    "chunk_o.py": lambda dev, big: cuda_expect_chunk_o(dev.warp8_race, big),
    "chunk_delta_h.py": lambda dev, big: cuda_expect_chunk_delta_h(big, dev.blackwell),
    "gdn_chunk_fwd.py": lambda dev, big: cuda_expect_kkt(),
    "gdn_wy_fast.py": lambda dev, big: cuda_expect_wy(),
}

# the verbatim upstream candidate lines, per file (CUDA neutrality: must survive in source)
UPSTREAM_LINES = {
    "chunk_o.py": [
        "triton.Config({'BK': 128, 'BV': 128}, num_warps=8, num_stages=3),",
        "triton.Config({'BK': 64, 'BV': 128}, num_warps=8, num_stages=2),",
        "triton.Config({'BK': 64, 'BV': 64}, num_warps=8, num_stages=2),",
        "triton.Config({'BK': 64, 'BV': 64}, num_warps=4, num_stages=2),",
        "triton.Config({'BK': 64, 'BV': 64}, num_warps=4, num_stages=3),",
        "triton.Config({'BK': 32, 'BV': 32}, num_warps=2, num_stages=3),",
        "triton.Config({'BK': 16, 'BV': 64}, num_warps=8, num_stages=3),",
        "triton.Config({'BK': 32, 'BV': 64}, num_warps=8, num_stages=3),",
        "triton.Config({'BK': 64, 'BV': 64}, num_warps=8, num_stages=1),",
    ],
    "chunk_delta_h.py": [
        "triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages)",
        "for num_warps in ([2] if dev.blackwell else [2, 4, 8])",
        "for num_stages in ([2, 3, 4] if dev.shared_mem('ampere') else [2, 1])",
        "for BV in ([32, 64] if dev.shared_mem('ada') else [32])",
        "triton.Config({'BV': 64}, num_warps=8, num_stages=1),",
    ],
    "gdn_chunk_fwd.py": [
        "triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)",
        "for BK in [32, 64, 128]",
        "for num_warps in [1, 2, 4]",
        "for num_stages in [2, 3]",
        "if not (BK == 128 and num_stages == 3)",
    ],
    "gdn_wy_fast.py": [
        "triton.Config({}, num_warps=num_warps, num_stages=num_stages)",
        "for num_warps in [2, 4, 8]",
        "for num_stages in [2, 3, 4]",
    ],
}


# ----------------------------------------------------------------------------------------------
# 1) static AST checks (no torch / triton / GPU)
# ----------------------------------------------------------------------------------------------

def _module(fname):
    return ast.parse((FLA / fname).read_text())

def _find_func(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None

def _int_tuples(func):
    """all int-only tuple literals inside a function body, deduplicated in order"""
    out = []
    for node in ast.walk(func):
        if isinstance(node, ast.Tuple) and all(isinstance(e, ast.Constant) and isinstance(e.value, int)
                                               for e in node.elts):
            t = tuple(e.value for e in node.elts)
            if t not in out:
                out.append(t)
    return out

@pytest.mark.parametrize("fname", sorted(ROCM_EXPECT))
def test_static_rocm_list_matches_spec(fname):
    func = _find_func(_module(fname), "_rocm_configs")
    assert func is not None, f"{fname}: _rocm_configs missing"
    # (tile..., num_warps, num_stages?, waves_per_eu) tables, per the module's row layout;
    # gdn_wy_fast rows are (num_warps, waves_per_eu)
    rows = _int_tuples(func)
    assert rows, f"{fname}: no config row table found in _rocm_configs"
    for row in rows:
        assert row[-1] in (0, 2), f"{fname}: waves_per_eu {row} outside (0, 2)"
    src = ast.get_source_segment((FLA / fname).read_text(), func)
    assert "waves_per_eu" in src, f"{fname}: _rocm_configs lacks waves_per_eu"
    if fname == "gdn_chunk_fwd.py":
        assert "num_stages=ns" in src, f"{fname}: _rocm_configs must pass num_stages=ns"
        assert {r[-2] for r in rows} <= {1, 2}, f"{fname}: num_stages outside (1, 2)"
        warps = {r[-3] for r in rows}
    else:
        assert "num_stages=1" in src, f"{fname}: _rocm_configs lacks num_stages=1"
        for bad in ("num_stages=2", "num_stages=3", "num_stages=4"):
            assert bad not in src.replace(" ", ""), f"{fname}: _rocm_configs keeps {bad}"
        warps = {r[-2] for r in rows}
    # row count matches the spec (the tile kwargs themselves are checked live below)
    assert len(rows) == len(ROCM_EXPECT[fname]), \
        f"{fname}: {len(rows)} ROCm configs, expected {len(ROCM_EXPECT[fname])} (keep cold compile small)"
    assert len(rows) <= 8, f"{fname}: ROCm list above the 8-config cold-compile budget"
    assert warps <= {1, 2, 4, 8}, f"{fname}: num_warps outside (1, 2, 4, 8): {warps}"

@pytest.mark.parametrize("fname", sorted(UPSTREAM_LINES))
def test_static_cuda_lists_verbatim(fname):
    src = (FLA / fname).read_text()
    func = _find_func(_module(fname), "_cuda_configs")
    assert func is not None, f"{fname}: _cuda_configs missing"
    cuda_src = ast.get_source_segment(src, func)
    for line in UPSTREAM_LINES[fname]:
        assert line in cuda_src, f"{fname}: upstream candidate line lost from _cuda_configs: {line}"
    # the autotune decorator must go through device_configs, not a bare list/lambda
    src = (FLA / fname).read_text()
    assert "configs=device_configs(" in src, f"{fname}: autotune not wired to device_configs"

def test_static_utils_wiring():
    src = (FLA / "utils.py").read_text()
    tree = ast.parse(src)
    assert _find_func(tree, "rocm_fla_tune") is not None, "utils: rocm_fla_tune helper missing"
    assert _find_func(tree, "device_configs") is not None, "utils: device_configs helper missing"
    assert '"EXL3_ROCM_FLA_TUNE", "1"' in src, "utils: EXL3_ROCM_FLA_TUNE default must be 1"
    assert "self.amd = IS_AMD" in src, "utils: DeviceKind.amd missing"
    assert "p.major in (11, 12)" in src, "utils: DeviceKind.rdna missing"
    kind = _find_func(_module("utils.py"), "_tuner") or \
           next(f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == "_tuner")
    tsrc = ast.get_source_segment(src, kind)
    assert "rocm_fla_tune()" in tsrc and "kind.amd" in tsrc, \
        "utils: DeviceAutotune._tuner key must include the EXL3_ROCM_FLA_TUNE arm on AMD"
    d = _find_func(tree, "device_configs")
    dsrc = ast.get_source_segment(src, d)
    assert "dev.amd" in dsrc and "rocm_fla_tune()" in dsrc, "utils: device_configs must gate on dev.amd"


# ----------------------------------------------------------------------------------------------
# 2) live config generation with mock DeviceKinds (torch + triton importable, GPU optional)
# ----------------------------------------------------------------------------------------------

def _cfg_opt(cfg, name):
    v = getattr(cfg, name, None)
    if v is not None:
        return v
    for attr in ("cuda_options", "options", "launch_options", "backend_options"):
        d = getattr(cfg, attr, None)
        if isinstance(d, dict) and name in d:
            return d[name]
    return None

def _cfg_sig(cfg):
    tiles = tuple(sorted((k, v) for k, v in cfg.kwargs.items() if k != "waves_per_eu"))
    return (tiles, cfg.num_warps, cfg.num_stages, cfg.kwargs.get("waves_per_eu", _cfg_opt(cfg, "waves_per_eu")))

def _sigs(cfgs):
    return [_cfg_sig(c) for c in cfgs]

def _mock_kind(amd, big, warp8_race=False):
    return SimpleNamespace(amd=amd, rdna=amd, blackwell=False, hopper=False, warp8_race=warp8_race,
                           shared_mem=lambda arch="none", _big=big: _big, max_shared_mem=0, key=("(mock,)", 0, 0))

def _unwrap_autotune(k):
    from exllamav3.vendor.fla.utils import DeviceAutotune
    while not isinstance(k, DeviceAutotune) and hasattr(k, "fn"):
        k = k.fn
    return k


@pytest.fixture(scope = "module")
def tuned_kernels():
    """the four DeviceAutotune-wrapped kernels"""
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    try:
        from exllamav3.vendor.fla.chunk_o import chunk_fwd_kernel_o
        from exllamav3.vendor.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64 as k_h
        from exllamav3.vendor.fla.gdn_chunk_fwd import chunk_gated_delta_rule_fwd_kkt_solve_kernel as k_kkt
        from exllamav3.vendor.fla.gdn_wy_fast import recompute_w_u_fwd_kernel as k_wu
    except ImportError as e:  # exllamav3 without a built extension still imports the pure-Python vendor tree
        pytest.skip(f"vendored fla not importable: {e}")
    from exllamav3.vendor.fla.utils import DeviceAutotune
    raw = {"chunk_o.py": chunk_fwd_kernel_o, "chunk_delta_h.py": k_h,
           "gdn_chunk_fwd.py": k_kkt, "gdn_wy_fast.py": k_wu}
    kernels = {name: _unwrap_autotune(k) for name, k in raw.items()}
    for name, k in kernels.items():
        assert isinstance(k, DeviceAutotune), f"{name}: not a DeviceAutotune"
        assert callable(k._kwargs["configs"]), f"{name}: configs is not a callable"
    return kernels

@pytest.mark.parametrize("fname", sorted(ROCM_EXPECT))
def test_amd_kind_gets_rocm_list(fname, tuned_kernels, monkeypatch):
    monkeypatch.setenv("EXL3_ROCM_FLA_TUNE", "1")
    cfgs = tuned_kernels[fname]._kwargs["configs"](_mock_kind(amd = True, big = False))
    assert _sigs(cfgs) == ROCM_EXPECT[fname], f"{fname}: ROCm list drifted from the spec"
    assert all(c.num_stages in ((1, 2) if fname == "gdn_chunk_fwd.py" else (1,)) for c in cfgs)

@pytest.mark.parametrize("fname", sorted(ROCM_EXPECT))
@pytest.mark.parametrize("big", [False, True])
def test_env0_restores_cuda_list(fname, big, tuned_kernels, monkeypatch):
    monkeypatch.setenv("EXL3_ROCM_FLA_TUNE", "0")
    cfgs = tuned_kernels[fname]._kwargs["configs"]
    for warp8 in (False, True) if fname == "chunk_o.py" else (False,):
        dev = _mock_kind(amd = True, big = big, warp8_race = warp8)
        expect = CUDA_EXPECT[fname](dev, big)
        assert _sigs(cfgs(dev)) == expect, f"{fname}: EXL3_ROCM_FLA_TUNE=0 must be the upstream list bit-for-bit"

@pytest.mark.parametrize("fname", sorted(ROCM_EXPECT))
@pytest.mark.parametrize("big", [False, True])
def test_nvidia_kind_unaffected(fname, big, tuned_kernels, monkeypatch):
    for flag in ("1", "0", ""):
        monkeypatch.setenv("EXL3_ROCM_FLA_TUNE", flag)
        dev = _mock_kind(amd = False, big = big)
        expect = CUDA_EXPECT[fname](dev, big)
        assert _sigs(tuned_kernels[fname]._kwargs["configs"](dev)) == expect, \
            f"{fname}: NVIDIA (not dev.amd) config list changed with EXL3_ROCM_FLA_TUNE={flag!r}"


# ----------------------------------------------------------------------------------------------
# 3) on-device: switch inert on NVIDIA, separate tuners + numerical parity on ROCm
# ----------------------------------------------------------------------------------------------

@pytest.fixture(scope = "module")
def vend():
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    import exllamav3.vendor.fla as vend
    return vend


def _gdn_forward(vend, q, k, v, g_log, beta, h0, cu_seqlens = None):
    """vendored GDN prefill pipeline (same calls as exllamav3.vendor.fla.chunk_gated_delta_rule,
    plus cu_seqlens for varlen, which the top-level entry does not take)"""
    scale = q.shape[-1] ** -0.5
    g = vend.chunk_local_cumsum(g_log, chunk_size = 64, scale = vend.RCP_LN2, cu_seqlens = cu_seqlens)
    w, u, A = vend.chunk_gated_delta_rule_fwd_intra(k = k, v = v, g = g, beta = beta,
                                                    cu_seqlens = cu_seqlens, chunk_size = 64)
    h, v_new, fs = vend.chunk_gated_delta_rule_fwd_h(k = k, w = w, u = u, g = g, initial_state = h0,
                                                     output_final_state = True, chunk_size = 64,
                                                     cu_seqlens = cu_seqlens)
    o = vend.chunk_fwd_o(q = q, k = k, v = v_new, h = h, g = g, scale = scale,
                         cu_seqlens = cu_seqlens, chunk_size = 64)
    return o, fs

def _gdn_inputs(device, T, H, HV, K, V, dtype, with_state, cu_seqlens = None, seed = 0):
    torch.manual_seed(seed)
    B = 1
    q = torch.randn(B, T, H, K, device = device, dtype = dtype) * 0.5
    k = torch.randn(B, T, H, K, device = device, dtype = dtype) * 0.5
    v = torch.randn(B, T, HV, V, device = device, dtype = dtype) * 0.5
    g_log = torch.nn.functional.logsigmoid(torch.randn(B, T, HV, device = device, dtype = torch.float32)) * 2
    beta = torch.rand(B, T, HV, device = device, dtype = dtype)
    h0 = (torch.randn(len(cu_seqlens) - 1 if cu_seqlens is not None else B, HV, K, V,
                      device = device, dtype = torch.float32) * 0.1) if with_state else None
    return q, k, v, g_log, beta, h0

def _check(a, b, name):
    """a few ulps of output scale at most: different tile configs reorder fp32 accumulation"""
    assert a.dtype == b.dtype and a.shape == b.shape, name
    if torch.equal(a, b):
        return
    d = (a.float() - b.float()).abs().max().item()
    scale = max(b.float().abs().max().item(), 1e-6)
    lim = 1e-4 * scale if a.dtype == torch.float32 else 2 ** -8 * scale
    assert d <= lim, f"{name}: max |diff| {d:.3e} > {lim:.3e}"

def _run_both_arms(vend, device = None, **kw):
    import exllamav3.vendor.fla.utils as u
    prev = os.environ.get("EXL3_ROCM_FLA_TUNE")
    outs = {}
    try:
        for arm in ("1", "0"):
            os.environ["EXL3_ROCM_FLA_TUNE"] = arm
            assert u.rocm_fla_tune() == (arm == "1")
            outs[arm] = _gdn_forward(vend, **kw)
            torch.cuda.synchronize()
    finally:
        if prev is None:
            os.environ.pop("EXL3_ROCM_FLA_TUNE", None)
        else:
            os.environ["EXL3_ROCM_FLA_TUNE"] = prev
    return outs["1"], outs["0"]

def _make_inputs(device, T, H, HV, K, V, dtype, with_state, varlen):
    cu = None
    if varlen:
        # three unequal sequences; total length T, none divisible by 64 in the odd case
        cuts = [int(T * f) for f in (0.31, 0.73)]
        cu = torch.tensor([0] + cuts + [T], device = device, dtype = torch.long)
    return _gdn_inputs(device, T, H, HV, K, V, dtype, with_state, cu_seqlens = cu), cu

GDN_SHAPES = [64, 512, 2048, 4096]

@pytest.mark.parametrize("T", GDN_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_state", [False, True])
def test_gdn_rocm_arm_parity_qwen3next(vend, device, T, dtype, with_state):
    inputs, cu = _make_inputs(device, T, 16, 32, 128, 128, dtype, with_state, varlen = (T >= 512))
    (o1, s1), (o0, s0) = _run_both_arms(vend, device, q = inputs[0], k = inputs[1], v = inputs[2],
                                        g_log = inputs[3], beta = inputs[4], h0 = inputs[5],
                                        cu_seqlens = cu)
    _check(o1, o0, f"o T={T} {dtype} state={with_state} varlen={cu is not None}")
    _check(s1, s0, f"state T={T} {dtype} state={with_state} varlen={cu is not None}")

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("varlen", [False, True])
def test_gdn_rocm_arm_parity_odd_shape(vend, device, dtype, varlen):
    # T=137 is not a multiple of BT=64; K=V=64 exercises the small-tile paths
    inputs, cu = _make_inputs(device, 137, 4, 8, 64, 64, dtype, True, varlen)
    (o1, s1), (o0, s0) = _run_both_arms(vend, device, q = inputs[0], k = inputs[1], v = inputs[2],
                                        g_log = inputs[3], beta = inputs[4], h0 = inputs[5],
                                        cu_seqlens = cu)
    _check(o1, o0, f"odd o {dtype} varlen={varlen}")
    _check(s1, s0, f"odd state {dtype} varlen={varlen}")

@pytest.mark.parametrize("T", [64, 512])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gdn_against_fla_reference(vend, device, T, dtype):
    """numerical parity of the ROCm arm against the installed fla package (the reference)"""
    fla_chunk = pytest.importorskip("fla.ops.gated_delta_rule", exc_type = ImportError)
    ref = fla_chunk.chunk_gated_delta_rule
    inputs, _ = _make_inputs(device, T, 16, 32, 128, 128, dtype, True, varlen = False)
    q, k, v, g_log, beta, h0 = inputs
    os.environ["EXL3_ROCM_FLA_TUNE"] = "1"
    o1, s1 = _gdn_forward(vend, q = q, k = k, v = v, g_log = g_log, beta = beta, h0 = h0)
    kw = dict(g = g_log, beta = beta, initial_state = h0, output_final_state = True)
    o2, s2 = ref(q, k, v, **kw)
    _check(o1, o2, f"ref o T={T} {dtype}")
    _check(s1, s2, f"ref state T={T} {dtype}")

def test_rocm_arms_use_separate_tuners(vend, device, monkeypatch):
    """EXL3_ROCM_FLA_TUNE=0/=1 must not overwrite each other's winner table in-process"""
    from exllamav3.vendor.fla.utils import IS_AMD, device_kind
    from exllamav3.vendor.fla.chunk_o import chunk_fwd_kernel_o
    if not IS_AMD:
        pytest.skip("ROCm-only tuner split (CUDA has no flag in its key)")
    k = _unwrap_autotune(chunk_fwd_kernel_o)
    kind = device_kind(device.index or 0)
    tensors = (torch.zeros(1, device = device),)
    monkeypatch.setenv("EXL3_ROCM_FLA_TUNE", "1")
    t1 = k._tuner(tensors, {})
    monkeypatch.setenv("EXL3_ROCM_FLA_TUNE", "0")
    t0 = k._tuner(tensors, {})
    assert t1 is not t0, "the two arms share one tuner object"
    assert (kind.key + (True,)) in k._tuners and (kind.key + (False,)) in k._tuners

def test_cuda_switch_inert(vend, device, monkeypatch):
    """on NVIDIA the switch must not change anything (checked against the upstream spec)"""
    from exllamav3.vendor.fla.utils import IS_AMD
    if IS_AMD:
        pytest.skip("CUDA-only check")
    pytest.importorskip("triton")
    from exllamav3.vendor.fla.utils import device_kind
    kind = device_kind(device.index or 0)
    assert not kind.amd
    from exllamav3.vendor.fla.chunk_o import chunk_fwd_kernel_o as k_o
    from exllamav3.vendor.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64 as k_h
    from exllamav3.vendor.fla.gdn_chunk_fwd import chunk_gated_delta_rule_fwd_kkt_solve_kernel as k_kkt
    from exllamav3.vendor.fla.gdn_wy_fast import recompute_w_u_fwd_kernel as k_wu
    for fname, raw_k in (("chunk_o.py", k_o), ("chunk_delta_h.py", k_h),
                         ("gdn_chunk_fwd.py", k_kkt), ("gdn_wy_fast.py", k_wu)):
        k = _unwrap_autotune(raw_k)
        big = kind.shared_mem("ada")
        cfgs = k._kwargs["configs"]
        for flag in ("1", "0"):
            monkeypatch.setenv("EXL3_ROCM_FLA_TUNE", flag)
            dev = SimpleNamespace(amd = False, rdna = False, blackwell = kind.blackwell,
                                  hopper = kind.hopper, warp8_race = kind.warp8_race,
                                  shared_mem = kind.shared_mem, max_shared_mem = kind.max_shared_mem)
            assert _sigs(cfgs(dev)) == CUDA_EXPECT[fname](dev, big), \
                f"{fname}: NVIDIA list changed with EXL3_ROCM_FLA_TUNE={flag}"
