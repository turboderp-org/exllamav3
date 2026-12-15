"""
GatedResidual prefill mix (ext.gr_mix_tiled, hc_mix_tiled.cu): the tiled deterministic kernels must match the fp32
torch reference (GatedResidual._mix_ref) to half-precision tolerance on every proj padding class, row count and both
module forms, agree with the cuBLAS GEMM path to the same tolerance, and be bit-reproducible run to run and across
GPU architectures (the property the TP replicated-routing design relies on). Also: the fused decode pair, the
shape fallback, source-weight release, the per-call int8 table derivation, and the weighted-copy handoff between
linked sites.
"""

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.hyperconnections import GatedResidual, hc_flush
import exllamav3.modules.gated_residual_triton as grt

pytestmark = [
    pytest.mark.cc(8, 0),
    pytest.mark.skipif(not getattr(ext, "HAS_GR_MIX_TILED", False), reason = "build without the tiled mix kernels"),
]

CASES = [
    # (D, rank, use_combine): padded proj rows 64 (NW 1), 128, 384 (Qwen3.8 shape), 512
    (256, 64, False),
    (256, 64, True),
    (1024, 320, True),
    (512, 512, False),
    (512, 448, True),
]
ROWS = [33, 64, 100, 257, 1000, 2048]


def make_site(device, D, rank, use_combine, seed = 0):
    torch.manual_seed(seed)
    H = 4
    m = GatedResidual(config = None, key = "site", hc_mult = H, hidden_size = D,
                      rms_norm_eps = 1e-6, use_combine = use_combine)
    m.device = device
    m.norm_w_raw = (torch.randn(H * D, device = device) * 0.1)
    down = torch.randn(rank, H * D, device = device) * (1.0 / (H * D) ** 0.5)
    up = torch.randn(H * D, rank, device = device) * (1.0 / rank ** 0.5)
    inject = torch.randn(H, H * D, device = device) * (1.0 / (H * D) ** 0.5) if use_combine else None
    m._prepare(down, up, inject, keep_source_weights = True)
    return m


def rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max()).item()


@pytest.mark.parametrize("D, rank, use_combine", CASES)
def test_tiled_matches_reference_and_gemm(device, D, rank, use_combine):
    m = make_site(device, D, rank, use_combine)
    assert m.tiled
    for R in ROWS:
        torch.manual_seed(R)
        x = torch.randn(1, R, 4, D, device = device) * 3.0
        ref_post, ref_mixed = m._mix_ref(x)
        ref_mixed = ref_mixed.view(R, D)
        post, mixed = m._mix(x)
        m.tiled = False
        post_g, mixed_g = m._mix(x)
        m.tiled = True
        assert rel(mixed, ref_mixed) < 3e-3, R
        assert rel(mixed, mixed_g) < 3e-3, R
        if use_combine:
            assert rel(post, ref_post.view(R, 4)) < 1e-3, R
            assert rel(post, post_g) < 1e-3, R
        else:
            assert post is None


@pytest.mark.parametrize("D, rank", [(2560, 320), (4096, 512), (1024, 320)])
def test_fused_decode_matches_reference(device, D, rank):
    # The fused decode pair (R <= FUSED_MAX_R) on the Qwen3.8 shape and a larger one
    m = make_site(device, D, rank, True)
    for R in (1, 2, 5, 8):
        torch.manual_seed(R)
        x = torch.randn(1, R, 4, D, device = device) * 3.0
        ref_post, ref_mixed = m._mix_ref(x)
        post, mixed = m._mix(x, cached = False)
        assert rel(mixed, ref_mixed.view(R, D)) < 3e-3, R
        assert rel(post, ref_post.view(R, 4)) < 1e-3, R
        post2, mixed2 = m._mix(x, cached = False)
        assert torch.equal(mixed, mixed2) and torch.equal(post, post2), R


def test_tiled_is_deterministic(device):
    m = make_site(device, 1024, 320, True)
    for R in (100, 2048):
        x = torch.randn(1, R, 4, 1024, device = device) * 3.0
        post_a, mixed_a = m._mix(x)
        post_a, mixed_a = post_a.clone(), mixed_a.clone()
        for _ in range(3):
            # different workspaces and other work in between must not change a bit
            torch.randn(2048, 2048, device = device) @ torch.randn(2048, 2048, device = device)
            post_b, mixed_b = m._mix(x)
            assert torch.equal(mixed_a, mixed_b)
            assert torch.equal(post_a, post_b)


def test_shape_fallback(device):
    # rank not a multiple of 64 -> cuBLAS path, still correct
    m = make_site(device, 256, 96, True)
    assert not m.tiled
    x = torch.randn(1, 200, 4, 256, device = device)
    ref_post, ref_mixed = m._mix_ref(x)
    post, mixed = m._mix(x)
    assert rel(mixed, ref_mixed.view(200, 256)) < 3e-3
    assert rel(post, ref_post.view(200, 4)) < 1e-3


@pytest.mark.multi_gpu(2)
def test_cross_device_identity(devices):
    # The int8 tensor-core path must agree bit for bit across GPU architectures
    torch.manual_seed(5)
    D, rank = 1024, 320
    H = 4
    norm = torch.randn(H * D) * 0.1
    down = torch.randn(rank, H * D) / (H * D) ** 0.5
    up = torch.randn(H * D, rank) / rank ** 0.5
    inject = torch.randn(H, H * D) / (H * D) ** 0.5
    devs = [d for d in devices if torch.cuda.get_device_capability(d) >= (8, 0)]
    if len(devs) < 2:
        pytest.skip("needs two devices of compute capability >= 8.0")
    for R in (100, 1000):
        x = torch.randn(1, R, H, D) * 3.0
        outs = []
        for dev in devs:
            with torch.cuda.device(dev):
                m = GatedResidual(config = None, key = "site", hc_mult = H, hidden_size = D,
                                  rms_norm_eps = 1e-6, use_combine = True)
                m.device = dev
                m.norm_w_raw = norm.to(dev)
                m._prepare(down.to(dev), up.to(dev), inject.to(dev), keep_source_weights = True)
                # TP passes "backend" in params to select the deterministic int8 tiled path
                post, mixed = m._mix(x.to(dev), params = {"backend": True})
                outs.append((post.cpu(), mixed.cpu()))
        for i in range(1, len(devs)):
            name = torch.cuda.get_device_name(devs[i])
            assert torch.equal(outs[0][0], outs[i][0]), (R, name)
            assert torch.equal(outs[0][1], outs[i][1]), (R, name)


def test_source_weights_released(device):
    # Inference loads drop the fp16 sources once the kernel tables exist; conversion keeps them
    m = make_site(device, 256, 64, True)
    assert m.down_h is not None
    torch.manual_seed(0)
    m2 = GatedResidual(config = None, key = "site", hc_mult = 4, hidden_size = 256, rms_norm_eps = 1e-6,
                       use_combine = True)
    m2.device = device
    m2.norm_w_raw = torch.randn(4 * 256, device = device) * 0.1
    m2._prepare(torch.randn(64, 1024, device = device), torch.randn(1024, 64, device = device),
                torch.randn(4, 1024, device = device))
    assert m2.tiled
    # One table set serves both kernel paths: the fp16 projection stays (the decode kernel reads it and the tiled
    # path derives its int8 tables per call), the checkpoint-layout up goes (the repacked copy remains)
    assert m2.up_h is None
    assert m2.proj_h is not None and m2.upx_h is not None
    assert not any(k for k in vars(m2) if k in ("fn_h", "proj_i8", "up_i8"))
    x = torch.randn(1, 100, 4, 256, device = device)
    m2._mix(x)                                   # tiled path still works
    m2._mix(x[:, :8])                            # fused decode path too
    with pytest.raises(AssertionError):
        m2.get_tensors()
    with pytest.raises(AssertionError):
        m2._mix_ref(x)


def test_tiled_tables_match_stored(device):
    # The per-call int8 derivation reproduces what a load-time copy would hold, bit for bit
    m = make_site(device, 1024, 320, True)

    def ws(shape, dtype):
        return torch.empty(shape, dtype = dtype, device = device)

    a = m._tiled_tables(ws)
    b = m._tiled_tables(ws)
    Mpad = m.proj_h.shape[0]
    ref_i8 = torch.empty((2, Mpad, 4 * 1024), dtype = torch.int8, device = device)
    ref_sb = torch.empty((Mpad,), dtype = torch.float, device = device)
    ext.det_quant_weight(m.proj_h, ref_i8, ref_sb)
    up_i8 = torch.empty((2, 4 * 1024, 320), dtype = torch.int8, device = device)
    up_sb = torch.empty((4 * 1024,), dtype = torch.float, device = device)
    ext.det_quant_weight(m.up_h, up_i8, up_sb)
    for x, y in zip(a, (ref_i8, ref_sb, up_i8, up_sb)):
        assert torch.equal(x, y)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


@pytest.mark.parametrize("D, rank", [(1024, 320), (2560, 320)])     # generic and decode-fast shapes
def test_weighted_copy_handoff(device, D, rank):
    # apply_ of one site emits the next site's weighted stream copy when not folding (TP, or ROCm);
    # the next mix must use it and agree with the in-kernel weighting to fp32 rounding, and both with the reference
    a, b = make_site(device, D, rank, True, seed = 1), make_site(device, D, rank, True, seed = 2)
    GatedResidual.link_sites([a, b])
    assert a.next_site is b and b.next_site is None
    for R, base_params in ((1, {"backend": True}), (3, {"backend": True}), (8, {"backend": True})):
        torch.manual_seed(R)
        x = torch.randn(1, R, 4, D, device = device) * 3.0
        y = torch.randn(1, R, D, device = device, dtype = torch.half)
        post = torch.rand(1, R, 4, device = device) * 2
        params = dict(base_params)
        x_ref = x + post.unsqueeze(-1) * y.float().unsqueeze(-2)
        a.apply_(x, y, post, None, params)
        assert rel(x, x_ref) < 1e-6            # (the kernel's update contracts to an FMA)
        ent = params["gr_weighted"]
        assert ent[0] is b
        assert torch.equal(ent[2], x.view(R, 4, D) * b.w_h.float().view(1, 4, D))
        post_h, _, mixed_h = (t.clone() if t is not None else None for t in b.mix(x, params))   # consumes the copy
        assert "gr_weighted" not in params
        post_k, _, mixed_k = (t.clone() if t is not None else None for t in b.mix(x, dict(base_params)))
        ref_post, ref_mixed = b._mix_ref(x)
        assert rel(mixed_h, ref_mixed.view(R, D)) < 3e-3, R
        assert rel(post_h.view(R, 4), ref_post.view(R, 4)) < 1e-3, R
        assert rel(mixed_h, mixed_k) < 1e-3, R
        assert rel(post_h, post_k) < 1e-4, R
        # and the kernel really reads the copy: a poisoned one changes the gates
        a.apply_(x, torch.zeros_like(y), post, None, params)
        params["gr_weighted"][2].mul_(0.0)
        post_p, _, _ = b.mix(x, params)
        assert rel(post_p, post_k) > 1e-2, R
    # Prefill row counts take the tiled path and emit no copy
    R = 100
    x = torch.randn(1, R, 4, D, device = device)
    y = torch.randn(1, R, D, device = device, dtype = torch.half)
    params = {}
    a.apply_(x, y, torch.rand(1, R, 4, device = device), None, params)
    assert "gr_weighted" not in params


@pytest.mark.parametrize("y_dtype", [torch.half, torch.float])
@pytest.mark.parametrize("R", [1, 2, 3, 4, 5, 8])
def test_decode_folded_apply_and_flush(device, y_dtype, R):
    # Decode rows (R <= DECODE_FOLD_MAX_R, non-TP): apply_ defers into the next linked GatedResidual's gr_mix,
    # ping-ponging the static post buffers across chained sites without aliasing, and flushing cleanly
    # before export_state_norm_keys or explicit hc_flush.
    D, rank = 2560, 320
    a = make_site(device, D, rank, True, seed = 20)
    b = make_site(device, D, rank, True, seed = 21)
    c = make_site(device, D, rank, True, seed = 22)
    mixer = make_site(device, D, rank, False, seed = 23)
    mixer.key = "final_mixer"
    GatedResidual.link_sites([a, b, c, mixer])

    torch.manual_seed(R + 100)
    x0 = torch.randn(1, R, 4, D, device = device) * 2.0
    y1 = torch.randn(1, R, D, device = device, dtype = y_dtype)
    y2 = torch.randn(1, R, D, device = device, dtype = y_dtype)
    y3 = torch.randn(1, R, D, device = device, dtype = y_dtype)

    # Reference: unfused TP path (runs eager hc_apply + gr_mix with gr_weighted)
    x_ref = x0.clone()
    p_tp = {"backend": True}
    p1_ref, _, m1_ref = (t.clone() if t is not None else None for t in a.mix(x_ref, p_tp))
    x_ref = a.apply_(x_ref, y1, p1_ref, None, p_tp)
    p2_ref, _, m2_ref = (t.clone() if t is not None else None for t in b.mix(x_ref, p_tp))
    x_ref = b.apply_(x_ref, y2, p2_ref, None, p_tp)
    p3_ref, _, m3_ref = (t.clone() if t is not None else None for t in c.mix(x_ref, p_tp))
    x_ref = c.apply_(x_ref, y3, p3_ref, None, p_tp)
    m4_ref = mixer.forward(x_ref, p_tp).clone()

    # Folded non-TP decode chain (reuses static cached post0/post1 ping-pong slots)
    x = x0.clone()
    params = {}
    p1, _, m1 = a.mix(x, params)
    assert torch.equal(m1, m1_ref) and torch.equal(p1, p1_ref)
    x = a.apply_(x, y1, p1, None, params)
    assert "hc_pending" in params and "gr_weighted" not in params
    p2, _, m2 = b.mix(x, params)
    assert "hc_pending" not in params
    assert p2.data_ptr() != p1.data_ptr()
    assert rel(m2, m2_ref) < 1e-3 and rel(p2, p2_ref) < 1e-4

    x = b.apply_(x, y2, p2, None, params)
    assert "hc_pending" in params
    p3, _, m3 = c.mix(x, params)
    assert "hc_pending" not in params
    assert p3.data_ptr() != p2.data_ptr()
    assert rel(m3, m3_ref) < 1e-3 and rel(p3, p3_ref) < 1e-4

    x = c.apply_(x, y3, p3, None, params)
    assert "hc_pending" in params
    m4 = mixer.forward(x, params)
    assert "hc_pending" not in params
    assert rel(x, x_ref) < 1e-6
    assert rel(m4, m4_ref) < 1e-3

    # Determinism across repeated runs
    x_det = x0.clone()
    p_det = {}
    q1, _, _ = a.mix(x_det, p_det)
    x_det = a.apply_(x_det, y1, q1, None, p_det)
    q2, _, n2 = b.mix(x_det, p_det)
    x_det = b.apply_(x_det, y2, q2, None, p_det)
    q3, _, n3 = c.mix(x_det, p_det)
    x_det = c.apply_(x_det, y3, q3, None, p_det)
    n4 = mixer.forward(x_det, p_det)
    assert torch.equal(x_det, x) and torch.equal(n4, m4)


def test_weighted_copy_rejected_when_stale(device):
    # A copy for another site, another stream tensor or another device is ignored (and consumed), and the mix
    # falls back to the in-kernel weighting
    D, rank = 1024, 320
    a, b = make_site(device, D, rank, True, seed = 1), make_site(device, D, rank, True, seed = 2)
    GatedResidual.link_sites([a, b])
    R = 4
    x = torch.randn(1, R, 4, D, device = device) * 3.0
    y = torch.randn(1, R, D, device = device, dtype = torch.half)
    params = {"backend": True}
    a.apply_(x, y, torch.rand(1, R, 4, device = device), None, params)
    ref_post, ref_mixed = b._mix_ref(x)
    # same site, different stream tensor (a moved copy): must not use the entry
    x2 = x.clone()
    xw = params["gr_weighted"][2]
    xw.fill_(0)                                   # a used copy would give garbage
    post, _, mixed = b.mix(x2, params)
    assert "gr_weighted" not in params
    assert rel(mixed, ref_mixed.view(R, D)) < 3e-3
    # entry addressed to another site
    a.apply_(x, y, torch.zeros(1, R, 4, device = device), None, params)
    params["gr_weighted"][2].fill_(0)
    post, _, mixed = a.mix(x, params)
    assert "gr_weighted" not in params
    assert rel(mixed, a._mix_ref(x)[1].view(R, D)) < 3e-3


def test_link_sites_chain(device):
    class Block:
        def __init__(self, attn_hc, mlp_hc):
            self.attn_hc, self.mlp_hc = attn_hc, mlp_hc

    class Other:
        pass

    s = [make_site(device, 256, 64, True, seed = i) for i in range(6)]
    mixer = make_site(device, 256, 64, False, seed = 9)
    GatedResidual.link_sites([Other(), Block(s[0], s[1]), Block(s[2], s[3]), Other(), Block(s[4], s[5]), mixer])
    assert s[0].next_site is s[1] and s[1].next_site is s[2] and s[2].next_site is s[3]
    assert s[3].next_site is None              # the foreign module breaks the chain
    assert s[4].next_site is s[5] and s[5].next_site is mixer and mixer.next_site is None


@pytest.mark.parametrize("D, rank, use_combine", [
    (256, 64, False),
    (256, 128, True),      # Mpad = 192 (non-128-aligned proj_h)
    (1024, 320, True),     # Mpad = 384 (Qwen3.8 shape)
    (512, 448, True),      # Mpad = 512
])
@pytest.mark.parametrize("use_cuda", [False, True], ids = ["triton", "cuda"])
def test_fast_triton_matches_tp_and_spikes(device, D, rank, use_combine, use_cuda, monkeypatch):
    monkeypatch.setattr(grt, "_GR_CUDA_ENABLE", use_cuda)
    m = make_site(device, D, rank, use_combine)
    for R in (9, 33, 257, 1025):
        torch.manual_seed(R)
        x = torch.randn(1, R, 4, D, device = device) * 3.0
        # Massive activation spikes and near-zero rows must not overflow/underflow fp16 dots
        x[0, 0, 2, 0] = 50000.0
        x[0, R - 1, 0, D - 1] = -80000.0
        x[0, R // 2, :, :] *= 1e-4
        ref_post, ref_mixed = m._mix_ref(x)
        post_fast, mixed_fast = m._mix(x, params = {})
        post_tp, mixed_tp = m._mix(x, params = {"backend": True})
        assert torch.isfinite(mixed_fast).all()
        assert rel(mixed_fast, ref_mixed.view(R, D)) < 3e-3, (D, rank, R)
        assert rel(mixed_fast, mixed_tp) < 3e-3, (D, rank, R)
        if use_combine:
            assert torch.isfinite(post_fast).all()
            assert rel(post_fast, ref_post.view(R, 4)) < 1e-3, (D, rank, R)
            assert rel(post_fast, post_tp) < 1e-3, (D, rank, R)
        else:
            assert post_fast is None


@pytest.mark.parametrize("y_dtype", [torch.half, torch.float])
@pytest.mark.parametrize("use_cuda", [False, True], ids = ["triton", "cuda"])
def test_prefill_folded_apply_and_flush(device, y_dtype, use_cuda, monkeypatch):
    monkeypatch.setattr(grt, "_GR_CUDA_ENABLE", use_cuda)
    D, rank = 1024, 320
    a = make_site(device, D, rank, True, seed = 10)
    b = make_site(device, D, rank, True, seed = 11)
    mixer = make_site(device, D, rank, False, seed = 12)
    mixer.key = "final_mixer"
    GatedResidual.link_sites([a, b, mixer])

    for R in (17, 100, 1050):
        torch.manual_seed(R)
        x0 = torch.randn(1, R, 4, D, device = device) * 2.0
        x0[0, 3, 1, 7] = 60000.0
        y1 = torch.randn(1, R, D, device = device, dtype = y_dtype)
        p1 = torch.rand(1, R, 4, device = device) * 2.0
        y2 = torch.randn(1, R, D, device = device, dtype = y_dtype)

        # Reference: unfused apply_ + _mix_ref
        x_ref = x0.clone()
        ext.hc_apply(x_ref.view(R, 4, D), y1.view(R, D), p1.view(R, 4), None, None, None)
        p2_ref, m2_ref = b._mix_ref(x_ref)
        x_ref2 = x_ref.clone()
        ext.hc_apply(x_ref2.view(R, 4, D), y2.view(R, D), p2_ref.view(R, 4), None, None, None)
        _, m3_ref = mixer._mix_ref(x_ref2)

        # Folded non-TP path: a.apply_ defers into b.mix, b.apply_ defers into mixer.forward
        params = {}
        x = x0.clone()
        x = a.apply_(x, y1, p1, None, params)
        assert "hc_pending" in params
        p2, _, m2 = b.mix(x, params)
        assert "hc_pending" not in params
        assert rel(x, x_ref) < 1e-6
        assert rel(m2.view(R, D), m2_ref.view(R, D)) < 3e-3
        assert rel(p2.view(R, 4), p2_ref.view(R, 4)) < 1e-3

        # Defer into final mixer with MTP trunk tap (export_state_norm_keys must flush before exporting)
        params["export_state_norm_keys"] = {mixer.key}
        x = b.apply_(x, y2, p2, None, params)
        assert "hc_pending" in params
        m3 = mixer.forward(x, params)
        assert "hc_pending" not in params
        assert rel(x, x_ref2) < 1e-5
        assert rel(params["export_states"][0], x_ref2.flatten(-2).half()) < 2e-3
        assert rel(m3.view(R, D), m3_ref.view(R, D)) < 3e-3

        # Explicit hc_flush works with comb=None
        x_fl = x0.clone()
        p_fl = {}
        a.apply_(x_fl, y1, p1, None, p_fl)
        assert "hc_pending" in p_fl
        hc_flush(p_fl)
        assert "hc_pending" not in p_fl
        assert rel(x_fl, x_ref) < 1e-6

        # TP ("backend" in params) defers into deterministic gr_mix_tiled for prefill (R > FUSED_MAX_R)
        x_tp = x0.clone()
        p_tp = {"backend": True}
        a.apply_(x_tp, y1, p1, None, p_tp)
        if b.tiled:
            assert "hc_pending" in p_tp
            p2_tp, _, m2_tp = b.mix(x_tp, p_tp)
            assert "hc_pending" not in p_tp
            assert rel(x_tp, x_ref) < 1e-6
            assert rel(m2_tp.view(R, D), m2_ref.view(R, D)) < 3e-3
            assert rel(p2_tp.view(R, 4), p2_ref.view(R, 4)) < 1e-3
        else:
            assert "hc_pending" not in p_tp
            assert rel(x_tp, x_ref) < 1e-6


@pytest.mark.parametrize("deferred", [False, True])
def test_load_exl3_projections(device, tmp_path, deferred):
    from testlib.checkpoint import module_config
    from testlib import exl3 as exl3_lib

    H, D, rank = 4, 256, 128
    key = "site"
    gen = exl3_lib.generator(42)

    down_t = exl3_lib.checkpoint_tensors(f"{key}.input_mix_weight_down", H * D, rank, 4, gen, codebook = "mcg")
    up_t = exl3_lib.checkpoint_tensors(f"{key}.input_mix_weight_up", rank, H * D, 4, gen, codebook = "mcg")
    down_t[f"{key}.input_mix_weight_down.suh"] = (down_t[f"{key}.input_mix_weight_down.suh"].float() / (H * D) ** 0.5).half()
    up_t[f"{key}.input_mix_weight_up.suh"] = (up_t[f"{key}.input_mix_weight_up.suh"].float() / rank ** 0.5).half()
    tensors = {
        f"{key}.hc_norm.weight": (torch.randn(H * D, generator = gen) * 0.1).half(),
        f"{key}.block_inject_weight.weight": (torch.randn(H, H * D, generator = gen) * 0.05).half(),
        **down_t,
        **up_t,
    }

    config = module_config(tensors, tmp_path)
    try:
        m = GatedResidual(
            config = config, key = key, hc_mult = H, hidden_size = D,
            rms_norm_eps = 1e-6, use_combine = True,
        )
        if deferred:
            config.stc.begin_deferred_load()
            try:
                m.load(device, keep_source_weights = True)
            finally:
                config.stc.end_deferred_load()
        else:
            m.load(device, keep_source_weights = True)

        ref_down = exl3_lib.dequant(
            down_t[f"{key}.input_mix_weight_down.trellis"].to(device),
            down_t[f"{key}.input_mix_weight_down.suh"],
            down_t[f"{key}.input_mix_weight_down.svh"],
            4, codebook = "mcg",
        ).T
        ref_up = exl3_lib.dequant(
            up_t[f"{key}.input_mix_weight_up.trellis"].to(device),
            up_t[f"{key}.input_mix_weight_up.suh"],
            up_t[f"{key}.input_mix_weight_up.svh"],
            4, codebook = "mcg",
        ).T

        assert m.rank == rank
        assert rel(m.down_h, ref_down) < 3e-3
        assert rel(m.up_h, ref_up) < 3e-3

        torch.manual_seed(0)
        x = torch.randn(1, 16, H, D, device = device)
        ref_post, ref_mixed = m._mix_ref(x)
        post, mixed = m._mix(x)
        assert rel(mixed, ref_mixed.view(16, D)) < 3e-3
        assert rel(post, ref_post.view(16, H)) < 1e-3

        # String device specs (e.g. model.load("cuda:0") or TP CPU staging load("cpu"))
        if not deferred:
            m_cpu = GatedResidual(
                config = config, key = key, hc_mult = H, hidden_size = D,
                rms_norm_eps = 1e-6, use_combine = True,
            )
            m_cpu.load("cpu", keep_source_weights = True)
            assert m_cpu.down_h.device.type == "cpu"
            assert rel(m_cpu.down_h.to(device), ref_down) < 3e-3
            assert rel(m_cpu.up_h.to(device), ref_up) < 3e-3
            m_cpu.unload()
    finally:
        config.stc.close()


@pytest.mark.parametrize("R", [4, 128], ids = ["decode", "prefill"])
@pytest.mark.parametrize("use_cuda", [False, True], ids = ["triton", "cuda"])
def test_monkeypatched_forward_flushes_hc_pending(device, R, use_cuda, recwarn, monkeypatch):
    monkeypatch.setattr(grt, "_GR_CUDA_ENABLE", use_cuda)
    # Issue #723: monkey-patching Module.forward (steering via out-of-place `o + delta`, or read-only
    # activation capture) must flush params["hc_pending"] at the patched boundary so neither the
    # inspected tensor nor the next site's mix loses a sublayer residual, while unpatched blocks keep
    # full cross-layer deferral.
    from exllamav3.modules.module import Module
    from exllamav3.modules.transformer import TransformerBlock
    from exllamav3.modules.hyperconnections import hc_flush
    from exllamav3.model.model_ls import Model_LSMixin

    class _DummySub(Module):
        def __init__(self, key, scale):
            super().__init__(config = None, key = key, qmap = None)
            self.scale = scale
            self.tp_reduce = False
            self.tp_owner = None

        def optimizer_targets(self):
            return []

        def forward(self, y, params):
            return (y * self.scale).half()

    def make_block(layer_idx, s_attn, s_mlp):
        blk = TransformerBlock(
            config = None, key = f"layers.{layer_idx}",
            attn_hc = s_attn, attn = _DummySub(f"layers.{layer_idx}.attn", 0.25 + 0.1 * layer_idx),
            mlp_hc = s_mlp, mlp = _DummySub(f"layers.{layer_idx}.mlp", -0.35 + 0.1 * layer_idx),
        )
        blk.device = device
        blk.layer_idx = layer_idx
        return blk

    D, rank = 256, 64
    sites = [make_site(device, D, rank, True, seed = 40 + i) for i in range(4)]
    GatedResidual.link_sites(sites)
    b0 = make_block(0, sites[0], sites[1])
    b1 = make_block(1, sites[2], sites[3])

    torch.manual_seed(R + 7)
    x0 = torch.randn(1, R, 4, D, device = device)
    delta = torch.randn_like(x0) * 0.2

    # 1. Unpatched path keeps hc_pending deferred across blocks
    x_unp = x0.clone()
    p_unp = {}
    x_unp = b0.forward(x_unp, p_unp)
    assert "hc_pending" in p_unp
    x_unp = b1.forward(x_unp, p_unp)
    hc_flush(p_unp)

    # Reference with explicit flush + out-of-place `o + delta` between b0 and b1
    x_ref = x0.clone()
    p_ref = {}
    x_ref = b0.forward(x_ref, p_ref)
    hc_flush(p_ref)
    mid_ref = x_ref.clone()
    x_ref = b1.forward(x_ref + delta, p_ref)
    hc_flush(p_ref)

    # 2. Monkey-patched b0.forward returning out-of-place `out + delta` (and reading `out`)
    seen_post = []
    orig_b0 = b0.forward

    def post_hook(x, params, *a, **k):
        out = orig_b0(x, params, *a, **k)
        assert "hc_pending" not in params
        seen_post.append(out.clone())
        return out + delta

    b0.forward = post_hook
    try:
        x_hook = x0.clone()
        p_hook = {}
        x_hook = b0.forward(x_hook, p_hook)
        x_hook = b1.forward(x_hook, p_hook)
        hc_flush(p_hook)
    finally:
        del b0.forward

    assert rel(seen_post[0], mid_ref) < 1e-6
    assert rel(x_hook, x_ref) < 1e-5
    assert not [w for w in recwarn.list if issubclass(w.category, RuntimeWarning)]

    # 3. Pre-hook on b1.forward via Model_LS.run_section sees b0's already-flushed residual
    seen_pre = []
    orig_b1 = b1.forward

    def pre_hook(x, params, *a, **k):
        assert "hc_pending" not in params
        seen_pre.append(x.clone())
        return orig_b1(x, params, *a, **k)

    from types import SimpleNamespace
    b1.forward = pre_hook
    try:
        stub = SimpleNamespace(
            fwd_modules = [(b0, 0, 0), (b1, 0, 1)],
            last_kv_module_idx_instance = (1, 0),
        )
        p_pre = {}
        x_pre = Model_LSMixin.run_section(stub, x0.clone(), p_pre, 0, 2, prefill = False)
        hc_flush(p_pre)
    finally:
        del b1.forward

    assert rel(seen_pre[0], mid_ref) < 1e-6
    assert rel(x_pre, x_unp) < 1e-5


@pytest.mark.parametrize("R", [4, 128], ids = ["decode", "prefill"])
@pytest.mark.parametrize("use_cuda", [False, True], ids = ["triton", "cuda"])
def test_hc_pending_pointer_mismatch_warns_once(device, R, use_cuda, monkeypatch):
    monkeypatch.setattr(grt, "_GR_CUDA_ENABLE", use_cuda)
    # Outside a monkey-patched Module.forward (e.g. a custom loop that does `x = x + delta`),
    # replacing the stream tensor while hc_pending is live emits a one-shot RuntimeWarning.
    import warnings
    from exllamav3.modules import hyperconnections as hc_mod

    monkeypatch.setattr(hc_mod, "_hc_mismatch_warned", False)
    D, rank = 256, 64
    a = make_site(device, D, rank, True, seed = 60)
    b = make_site(device, D, rank, True, seed = 61)
    GatedResidual.link_sites([a, b])

    torch.manual_seed(R + 99)
    x = torch.randn(1, R, 4, D, device = device)
    y = torch.randn(1, R, D, device = device, dtype = torch.half)
    post = torch.rand(1, R, 4, device = device)
    delta = torch.randn_like(x) * 0.1

    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        params = {}
        a.apply_(x, y, post, None, params)
        assert "hc_pending" in params
        b.mix(x + delta, params)
        # Second mismatch must not spam
        a.apply_(x, y, post, None, params)
        b.mix(x + delta, params)

    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(rt_warns) == 1
    assert "hc_pending" in str(rt_warns[0].message)
