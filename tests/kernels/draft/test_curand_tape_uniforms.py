"""
ext.curand_tape_uniforms: Philox uniforms keyed (rand_u32, token_id) for ZE
reweighting. The load-bearing property is that it uses the same cuRAND
stream as the sampler kernels: gumbel_noise_f16(rand_u32) adds
gumbel(u_idx) to logits, so -log(-log(u)) from curand_tape_uniforms must
match the noise gumbel_noise_f16 produces for the same rand_u32.
"""
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext


def test_deterministic_range_and_sensitivity(device):
    r = torch.tensor([1001, 2002], dtype=torch.long, device=device)
    ids = torch.tensor([[0, 1, 2, 3], [5, 6, 7, 8]], dtype=torch.long, device=device)
    u1 = ext.curand_tape_uniforms(r, ids)
    u2 = ext.curand_tape_uniforms(r, ids)
    assert u1.shape == (2, 4) and u1.dtype == torch.float32
    torch.testing.assert_close(u1, u2, atol=0, rtol=0)
    assert bool((u1 > 0).all()) and bool((u1 <= 1).all())
    # Different seed or token changes the uniform.
    assert not torch.equal(u1, ext.curand_tape_uniforms(r + 1, ids))
    assert not torch.equal(u1, ext.curand_tape_uniforms(r, ids + 1))


def test_matches_sampler_gumbel_stream(device):
    # token_ids are the subsequence index in both kernels: curand_init(seed,
    # token, 0) then one curand_uniform. With zero logits, gumbel_noise_f16
    # outputs exactly gumbel(u) = -log(-log(u)).
    seed = 12345
    k = 64
    ids = torch.arange(k, dtype=torch.long, device=device).unsqueeze(0)
    u = ext.curand_tape_uniforms(torch.tensor([seed], dtype=torch.long, device=device), ids)[0]
    noise_in = torch.zeros(k, dtype=torch.half, device=device)
    noise_out = torch.zeros_like(noise_in)
    ext.gumbel_noise_f16(noise_in, noise_out, seed)
    expected = (-torch.log(-torch.log(u.clamp(min=1e-20)))).half()
    torch.testing.assert_close(noise_out.float(), expected.float(), atol=1e-2, rtol=1e-2)
