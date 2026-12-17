"""
Parity tests for batched quantization and state-advance optimizations:
  - block_ldl (bmm + keep_H=False) and scaled_ldl_batch vs scaled_ldl
  - refit_scales (cached HW, algebraic damping error) and refit_scales_batch vs reference
  - vectorized g_scale_search_batch vs per-pair fallback
  - store_state in-place CPU buffer reuse and GPU-side state_dtype casting
"""

import pytest
import torch

from exllamav3.modules.quant.exl3_lib import quantize as qlib
from exllamav3.conversion import convert_model as cm


def _spd_matrix(k, device, seed):
    g = torch.Generator(device = device).manual_seed(seed)
    a = torch.randn((k, k), dtype = torch.float, device = device, generator = g)
    return (a.T @ a) / k + 0.25 * torch.eye(k, dtype = torch.float, device = device)


def _ref_refit_scales(weight, weight_q, H, su, sv, rounds = 2, damping = 0.0):
    """Original unbatched reference refit_scales formula."""
    dev = weight_q.device
    H = H.to(dev)
    if damping > 0.0:
        d_off = damping * H.diagonal().mean().item()
        H_err = H.clone()
        H_err.diagonal().sub_(d_off)
    else:
        H_err = H
    k, n = weight_q.shape
    Q = weight_q.clone()
    W = weight.to(dev).float()
    su = su.float().to(dev).view(k, 1).clone()
    sv = sv.float().to(dev).view(1, n).clone()
    den_err = (W * (H_err @ W)).sum().item()
    for _ in range(rounds):
        HW = H @ W
        HQ = H @ Q
        num = (Q * HW).sum(0)
        dn = (Q * HQ).sum(0)
        c = torch.where(dn > 1e-30, num / dn.clamp(min = 1e-30), torch.ones_like(num))
        Q *= c.view(1, n)
        sv *= c.view(1, n)
        A = (Q @ Q.T) * H
        A.diagonal().add_(1e-6 * A.diagonal().mean())
        b_ = (Q * (H @ W)).sum(1)
        r = torch.linalg.solve(A, b_)
        r = torch.where(torch.isfinite(r) & (r > 0), r, torch.ones_like(r))
        Q *= r.view(k, 1)
        su *= r.view(k, 1)
    E = W - Q
    e_after = (E * (H_err @ E)).sum().item() / max(den_err, 1e-30)
    return Q, su, sv, e_after


@pytest.mark.parametrize("shared_H", [True, False])
@torch.inference_mode()
def test_scaled_ldl_batch_matches_single(device, shared_H):
    B, k = 6, 256
    qa = {"sigma_reg": 0.025}
    if shared_H:
        H0 = _spd_matrix(k, device, 10)
        H_list = [H0] * B
    else:
        H_list = [_spd_matrix(k, device, 10 + i) for i in range(B)]
    g = torch.Generator(device = device).manual_seed(77)
    su_list = [torch.rand((k, 1), device = device, generator = g) + 0.2 for _ in range(B)]

    ref = torch.stack([qlib.scaled_ldl(H_list[i], su_list[i], qa) for i in range(B)])
    got = qlib.scaled_ldl_batch(H_list, su_list, [qa] * B, shared_H = shared_H)
    torch.testing.assert_close(got, ref, rtol = 1e-4, atol = 1e-5)


@pytest.mark.parametrize("shared_H", [True, False])
@pytest.mark.parametrize("damping", [0.0, 0.025 / 1.025])
@torch.inference_mode()
def test_refit_scales_single_and_batch_match_ref(device, shared_H, damping):
    B, k, n = 5, 256, 128
    g = torch.Generator(device = device).manual_seed(202)
    W_list = [torch.randn((k, n), dtype = torch.float, device = device, generator = g) * 0.5 for _ in range(B)]
    Q_list = [w + torch.randn((k, n), dtype = torch.float, device = device, generator = g) * 0.05 for w in W_list]
    su_list = [torch.rand((k, 1), dtype = torch.float, device = device, generator = g) + 0.5 for _ in range(B)]
    sv_list = [torch.rand((1, n), dtype = torch.float, device = device, generator = g) + 0.5 for _ in range(B)]
    H_list = [_spd_matrix(k, device, 50)] * B if shared_H else [_spd_matrix(k, device, 50 + i) for i in range(B)]

    # Reference vs optimized single refit_scales
    ref_su, ref_sv, ref_err = [], [], []
    for i in range(B):
        _, rsu, rsv, re = _ref_refit_scales(W_list[i], Q_list[i], H_list[i], su_list[i], sv_list[i], damping = damping)
        _, gsu, gsv, _, ge = qlib.refit_scales(W_list[i], Q_list[i].clone(), H_list[i], su_list[i], sv_list[i],
                                               damping = damping, report_before = False)
        torch.testing.assert_close(gsu, rsu, rtol = 1e-4, atol = 1e-5)
        torch.testing.assert_close(gsv, rsv, rtol = 1e-4, atol = 1e-5)
        assert abs(ge - re) < 1e-5
        ref_su.append(rsu)
        ref_sv.append(rsv)
        ref_err.append(re)

    # Batched refit_scales_batch vs reference
    bsu, bsv, berr = qlib.refit_scales_batch(
        W_list, [q.clone() for q in Q_list], H_list[:1] if shared_H else H_list,
        su_list, sv_list, shared_H = shared_H, damping = damping,
    )
    for i in range(B):
        torch.testing.assert_close(bsu[i], ref_su[i], rtol = 1e-4, atol = 1e-5)
        torch.testing.assert_close(bsv[i], ref_sv[i], rtol = 1e-4, atol = 1e-5)
        assert abs(berr[i] - ref_err[i]) < 1e-5


@torch.inference_mode()
def test_g_scale_search_batch_vectorized_matches_single(device):
    g = torch.Generator(device = device).manual_seed(33)
    samples = [torch.randn((96, 256), dtype = torch.float, device = device, generator = g) for _ in range(4)]
    qa = {"K": 4, "devices": [device.index or 0], "mcg": False, "mul1": True}
    batch_res = qlib.g_scale_search_batch(samples, qa)
    single_res = [qlib.g_scale_search_batch([s], qa)[0] for s in samples]
    for (bs, bm), (ss, sm) in zip(batch_res, single_res):
        assert abs(bs - ss) < 1e-5
        torch.testing.assert_close(bm, sm, rtol = 1e-5, atol = 1e-6)


@torch.inference_mode()
def test_store_state_reuses_cpu_buffer_and_casts_on_gpu(device, monkeypatch):
    # 1. Exact shape/dtype match -> reuses CPU buffer in-place (zero new allocation)
    monkeypatch.setattr(cm, "state_dtype", None)
    cpu_buf = torch.zeros((1, 16, 4, 32), dtype = torch.float)
    ptr_before = cpu_buf.data_ptr()
    rs = torch.randn((1, 16, 4, 32), dtype = torch.float, device = device)
    out = cm.store_state(rs, cpu_buf)
    assert out is cpu_buf and out.data_ptr() == ptr_before
    torch.testing.assert_close(out, rs.cpu(), rtol = 0, atol = 0)

    # 2. state_dtype set -> casts on GPU and reuses half CPU buffer in-place
    monkeypatch.setattr(cm, "state_dtype", torch.half)
    cpu_half = torch.zeros((1, 16, 4, 32), dtype = torch.half)
    ptr_half = cpu_half.data_ptr()
    out2 = cm.store_state(rs, cpu_half)
    assert out2 is cpu_half and out2.data_ptr() == ptr_half
    torch.testing.assert_close(out2, rs.half().cpu(), rtol = 0, atol = 0)

    # 3. Shape mismatch (e.g. ExpandStreams) -> safely allocates new CPU tensor
    cpu_3d = torch.zeros((1, 16, 32), dtype = torch.half)
    out3 = cm.store_state(rs, cpu_3d)
    assert out3.shape == (1, 16, 4, 32) and out3.dtype == torch.half
    torch.testing.assert_close(out3, rs.half().cpu(), rtol = 0, atol = 0)
