"""
Attention over a quantized K/V cache computed in fp64 from the unpacked cache, the reference for the paged attention kernels
"""
import torch

from exllamav3.constants import PAGE_SIZE


def unpack(words, scales, bits):
    """The values of a cache (..., groups of 32, bits) -> (..., groups * 32) in fp64"""
    raw, at, j = torch.zeros(*words.shape[:-1], 32, dtype = torch.int64, device = words.device), 0, torch.arange(32, device = words.device)
    for b in (8, 4, 2, 1):
        if bits & b:
            raw = raw << b | (words.long()[..., at + j * b // 32] >> j * b % 32) & (1 << b) - 1
            at += b
    h = torch.ones(1, 1, dtype = torch.float64, device = words.device)
    for _ in range(5):
        h = torch.kron(h, h.new_tensor([[1, 1], [1, -1]]))
    return ((raw - (2 ** (bits - 1) - 0.5)) * scales.double()[..., None] / 2 ** (bits - 1) @ (h / 32 ** 0.5)).flatten(-2)


def exact_attention(q, k, v, k_cache, v_cache, block_table, cache_seqlens, causal, softmax_scale, qc, pre_appended_len, n_kv_heads_override, **_):
    """In the place of the Triton functions, for a causal chunk whose K and V are in the cache"""
    (k_scales, v_scales, k_bits, v_bits), (bsz, q_len, heads, hd), kv = qc, q.shape, n_kv_heads_override
    assert causal and k is None and pre_appended_len == q_len
    out = torch.empty_like(q)
    for b in range(bsz):
        past = int(cache_seqlens[b])
        pages = block_table[b].long()[: -(-(past + q_len) // PAGE_SIZE)]
        read = lambda c, s, bits: unpack(c[pages].view(-1, kv * hd // 32, bits), s[pages].view(-1, kv * hd // 32), bits)[: past + q_len].view(-1, kv, hd)
        hidden = torch.arange(past + q_len, device = q.device) > past + torch.arange(q_len, device = q.device)[:, None]
        score = torch.einsum("qkgd,tkd->kgqt", q[b].double().view(q_len, kv, -1, hd), read(k_cache, k_scales, k_bits)) * softmax_scale
        out[b] = torch.einsum("kgqt,tkd->qkgd", score.masked_fill(hidden, -torch.inf).softmax(-1), read(v_cache, v_scales, v_bits)).reshape(q_len, heads, hd)
    return out
