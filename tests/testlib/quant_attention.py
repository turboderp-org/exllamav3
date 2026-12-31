"""
FP64 reference attention over quantized (2..8 bit, mixed K/V) and FP16 paged K/V caches,
supporting causal/non-causal masking, sliding windows, logit softcapping, static per-head
sinks, and unequal-length batches (including -1 sentinel trailing block_table entries).
"""

import torch

from exllamav3.constants import PAGE_SIZE


def unpack(words: torch.Tensor, scales: torch.Tensor, bits: int) -> torch.Tensor:
    """Unpack quantized cache groups (..., groups, bits) -> (..., groups * 32) in fp64."""
    raw = torch.zeros(*words.shape[:-1], 32, dtype = torch.int64, device = words.device)
    at = 0
    j = torch.arange(32, device = words.device)
    for b in (8, 4, 2, 1):
        if bits & b:
            raw = (raw << b) | ((words.long()[..., at + j * b // 32] >> (j * b % 32)) & ((1 << b) - 1))
            at += b
    h = torch.ones(1, 1, dtype = torch.float64, device = words.device)
    for _ in range(5):
        h = torch.kron(h, h.new_tensor([[1, 1], [1, -1]]))
    return ((raw - (2 ** (bits - 1) - 0.5)) * scales.double()[..., None] / (2 ** (bits - 1)) @ (h / (32 ** 0.5))).flatten(-2)


def exact_attention(
    q: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    causal: bool = True,
    softmax_scale: float | None = None,
    window_size: int | tuple[int, int] | None = None,
    softcap: float = 0.0,
    sinks: torch.Tensor | None = None,
    qc: tuple | None = None,
    pre_appended_len: int = 0,
    n_kv_heads_override: int | None = None,
    **_,
) -> torch.Tensor:
    """FP64 reference matching paged_attn_triton_{decode,prefill} over quantized or FP16 caches."""
    bsz, q_len, heads, hd = q.shape
    scale = (hd ** -0.5) if softmax_scale is None else float(softmax_scale)
    if window_size is None:
        wl, wr = -1, -1
    elif isinstance(window_size, int):
        wl, wr = (-1, -1) if window_size < 0 else (window_size, 0)
    else:
        wl, wr = int(window_size[0]), int(window_size[1])

    if qc is not None:
        k_scales, v_scales, k_bits, v_bits = qc
        kv = n_kv_heads_override
        page_size = k_cache.shape[1]
        assert k is None and pre_appended_len == q_len
    else:
        page_size = k_cache.shape[1]
        kv = k_cache.shape[2]
        assert (k is None and pre_appended_len == q_len) or (k is not None and k.shape[1] == q_len)

    out = torch.empty_like(q)
    for b in range(bsz):
        past = int(cache_seqlens[b])
        total = past + q_len
        n_pages = -(-total // page_size)
        pages = block_table[b, :n_pages].long()
        if qc is not None:
            def read(c, s, bits):
                return unpack(c[pages].view(-1, kv * hd // 32, bits), s[pages].view(-1, kv * hd // 32), bits)[:total].view(-1, kv, hd)
            k_full = read(k_cache, k_scales, k_bits)
            v_full = read(v_cache, v_scales, v_bits)
        else:
            k_full = k_cache[pages].reshape(-1, kv, hd)[:total].double()
            v_full = v_cache[pages].reshape(-1, kv, hd)[:total].double()
            if k is not None:
                k_full = k_full.clone()
                v_full = v_full.clone()
                k_full[past:total] = k[b].double()
                v_full[past:total] = v[b].double()

        t_idx = torch.arange(total, device = q.device)[None, :]
        q_pos = past + torch.arange(q_len, device = q.device)[:, None]
        hidden = torch.zeros((q_len, total), dtype = torch.bool, device = q.device)
        if causal:
            hidden |= t_idx > q_pos
        elif wr >= 0:
            hidden |= t_idx > q_pos + wr
        if wl >= 0:
            hidden |= t_idx < q_pos - wl

        score = torch.einsum("qkgd,tkd->kgqt", q[b].double().view(q_len, kv, -1, hd), k_full) * scale
        if softcap and softcap > 0.0:
            score = torch.tanh(score / float(softcap)) * float(softcap)
        score = score.masked_fill(hidden[None, None, :, :], -torch.inf)
        if sinks is not None:
            sk = sinks.double().view(kv, -1, 1, 1).expand(kv, heads // kv, q_len, 1)
            probs = torch.cat([score, sk], dim = -1).softmax(-1)[..., :-1]
        else:
            probs = score.softmax(-1)
            probs = torch.nan_to_num(probs, nan = 0.0)
        out[b] = torch.einsum("kgqt,tkd->qkgd", probs, v_full).reshape(q_len, heads, hd).to(q.dtype)
    return out


def random_chunk(
    device,
    head_dim: int,
    n_kv: int,
    group: int,
    bits: tuple[int, int] | None,
    bsz: int,
    q_len: int,
    past: int,
    spread: float,
    *,
    causal: bool = True,
    window_size: int | tuple[int, int] | None = None,
    softcap: float = 0.0,
    sinks: bool = False,
    sentinel_unused_pages: bool = False,
    append_fp16_kv: bool = False,
) -> dict:
    """Build arguments for paged_attn_triton_{decode,prefill} over quantized (`bits=(kb, vb)`)
    or FP16 (`bits=None`) caches with shuffled pages; batch>1 sequences have unequal lengths."""
    torch.cuda.manual_seed_all(past + q_len + (bits[0] * 17 + bits[1] if bits else 99))
    lens = [past // (b + 1) for b in range(bsz)]
    per_seq = -(-(past + q_len) // PAGE_SIZE)
    bt = torch.randperm(bsz * per_seq, device = device, dtype = torch.int32).view(bsz, per_seq)
    if sentinel_unused_pages:
        for b in range(bsz):
            used_b = -(-(lens[b] + q_len) // PAGE_SIZE)
            if used_b < per_seq:
                bt[b, used_b:] = -1

    q = torch.randn(bsz, q_len, n_kv * group, head_dim, device = device).half()
    sinks_t = (torch.randn(n_kv * group, device = device, dtype = torch.float32) * 2.0) if sinks else None
    seqlens = torch.tensor(lens, dtype = torch.int32, device = device)

    if bits is not None:
        groups = n_kv * head_dim // 32
        words = lambda b: torch.randint(-2 ** 31, 2 ** 31 - 1, (bsz * per_seq, PAGE_SIZE, groups * b), dtype = torch.int32, device = device)
        scales = lambda: (torch.rand(bsz * per_seq, PAGE_SIZE, groups, device = device) * torch.rand(bsz * per_seq, 1, 1, device = device) * spread).half()
        return dict(
            q = q, k = None, v = None, k_cache = words(bits[0]), v_cache = words(bits[1]),
            block_table = bt, cache_seqlens = seqlens, causal = causal,
            softmax_scale = head_dim ** -0.5, window_size = window_size, softcap = softcap,
            sinks = sinks_t, qc = (scales(), scales(), *bits), pre_appended_len = q_len,
            n_kv_heads_override = n_kv, max_kv_len = past,
        )
    else:
        kc = (torch.randn(bsz * per_seq, PAGE_SIZE, n_kv, head_dim, device = device) * min(spread, 2.0) * 0.25).half()
        vc = (torch.randn(bsz * per_seq, PAGE_SIZE, n_kv, head_dim, device = device) * min(spread, 2.0) * 0.25).half()
        k_in = (torch.randn(bsz, q_len, n_kv, head_dim, device = device) * 0.25).half() if append_fp16_kv else None
        v_in = (torch.randn(bsz, q_len, n_kv, head_dim, device = device) * 0.25).half() if append_fp16_kv else None
        return dict(
            q = q, k = k_in, v = v_in, k_cache = kc, v_cache = vc,
            block_table = bt, cache_seqlens = seqlens, causal = causal,
            softmax_scale = head_dim ** -0.5, window_size = window_size, softcap = softcap,
            sinks = sinks_t, qc = None, pre_appended_len = 0 if append_fp16_kv else q_len,
            n_kv_heads_override = None, max_kv_len = past,
        )
