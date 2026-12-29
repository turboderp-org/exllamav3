"""
Attention over a quantized K/V cache computed in fp64 from the unpacked cache, the reference for the paged attention kernels, and random
chunks for the prefill ones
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


def random_chunk(device, head_dim, n_kv, group, bits, bsz, q_len, past, spread):
    """Arguments of paged_attn_triton_prefill for a chunk over random cache contents, pages shuffled, the second sequence half as long"""
    torch.cuda.manual_seed_all(past + q_len)
    per_seq, groups = -(-(past + q_len) // PAGE_SIZE), n_kv * head_dim // 32
    words = lambda b: torch.randint(-2 ** 31, 2 ** 31 - 1, (bsz * per_seq, PAGE_SIZE, groups * b), dtype = torch.int32, device = device)
    scales = lambda: (torch.rand(bsz * per_seq, PAGE_SIZE, groups, device = device) * torch.rand(bsz * per_seq, 1, 1, device = device) * spread).half()
    return dict(
        q = torch.randn(bsz, q_len, n_kv * group, head_dim, device = device).half(), k = None, v = None, k_cache = words(bits[0]), v_cache = words(bits[1]),
        block_table = torch.randperm(bsz * per_seq, device = device, dtype = torch.int32).view(bsz, per_seq),
        cache_seqlens = torch.tensor([past // (b + 1) for b in range(bsz)], dtype = torch.int32, device = device),
        causal = True, softmax_scale = head_dim ** -0.5, qc = (scales(), scales(), *bits), pre_appended_len = q_len, n_kv_heads_override = n_kv, max_kv_len = past,
    )
