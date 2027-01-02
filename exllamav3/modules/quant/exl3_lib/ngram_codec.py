"""
Codec for trellis-quantized embedding rows: hashed n-gram tables (the exl3_ngram_trellis format
produced by util/convert_ngram.py) and token embedding tables.

A ring is a tail-biting trellis over the mul1 codebook plus an fp16 scale, packed as
(1 + dim * K / 16) little-endian uint16 words (stored as int16): word 0 holds the scale's bit
pattern, the remaining words hold the dim * K bit ring bitstream where stream bits
[i*K, (i+1)*K) are the low K bits of position i's 16-bit trellis state. The state's higher bits
are the symbols of the preceding positions, K bits each (mod dim).

N-gram rows are a single 160-wide ring with a per-hash-head bias vector:

    row[i] = decode_mul1(state_i) * scale + head_bias[head]

Token embedding rows are zero-padded to a multiple of 256 and split into 256-wide groups, one
ring each, stored back to back. Groups are rotated before quantization, so the elements the
trellis sees are near Gaussian whatever the table's own statistics:

    group = signs[g] * hadamard(decode_mul1(states) * scale)
"""

from __future__ import annotations
import torch

ROW_DIM = 160       # n-gram row
GROUP_DIM = 256     # token embedding group
MUL1 = 0x83DCD12D


def words_per_row(K: int, dim: int = ROW_DIM) -> int:
    return 1 + dim * K // 16


def ring_dim(words: int, K: int) -> int:
    return (words - 1) * 16 // K


def mul1_codebook(device) -> torch.Tensor:
    """All 65536 decoded mul1 values, bit-exact with decode_3inst<2> (fp16)."""
    s = torch.arange(65536, dtype = torch.int64, device = device)
    prod = (s * MUL1) & 0xFFFFFFFF
    bsum = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
    h = (1024 + bsum).float()
    k_inv = torch.tensor([0x1eee], dtype = torch.uint16).view(torch.float16).float().item()
    k_bias = torch.tensor([0xc931], dtype = torch.uint16).view(torch.float16).float().item()
    return (h * k_inv + k_bias).to(torch.float16)


_PACK_CHUNK_ELEMS = 131072
_UNPACK_CHUNK_ELEMS = 131072
_HADAMARD_CHUNK_BYTES = 2 * 1024 * 1024


def _pack_group16_plan(K: int) -> list[list[tuple[int, int, int, int]]]:
    """Static bit-packing plan for 16 K-bit symbols -> K 16-bit words."""
    plan = []
    for w in range(K):
        b0 = 16 * w
        b1 = b0 + 15
        s0 = b0 // K
        s1 = b1 // K
        terms = []
        for j in range(s0, s1 + 1):
            sym_lo = j * K
            sym_hi = sym_lo + K - 1
            ov_lo = max(b0, sym_lo)
            ov_hi = min(b1, sym_hi)
            width = ov_hi - ov_lo + 1
            src_shift = ov_lo - sym_lo
            dst_shift = ov_lo - b0
            src_mask = (1 << width) - 1
            terms.append((j, src_shift, src_mask << src_shift, dst_shift))
        plan.append(terms)
    return plan


def pack_rows(states: torch.Tensor, scales_f16: torch.Tensor, K: int) -> torch.Tensor:
    """
    states: (N, dim) int16/int32/int64 trellis states from quantize_tiles
    scales_f16: (N,) float16 ring scales
    Returns (N, 1 + dim * K / 16) int16 packed rings.
    """
    N, dim = states.shape
    dev = states.device
    words = dim * K // 16
    out = torch.empty((N, 1 + words), dtype = torch.int16, device = dev)
    if N == 0:
        return out
    out[:, 0] = scales_f16.to(torch.float16).view(torch.int16)
    if words == 0:
        return out

    mask = (1 << K) - 1
    chunk = max(1, _PACK_CHUNK_ELEMS // max(dim, 1))
    use_group16 = (dim % 16 == 0) and (K not in (1, 2, 4, 8))
    if use_group16:
        plan = _pack_group16_plan(K)
        groups = dim // 16
    elif K not in (1, 2, 4, 8):
        gen_plan = []
        for w in range(words):
            b0 = 16 * w
            b1 = b0 + 15
            s0 = b0 // K
            s1 = b1 // K
            terms = []
            for j in range(s0, s1 + 1):
                sym_lo = j * K
                sym_hi = sym_lo + K - 1
                ov_lo = max(b0, sym_lo)
                ov_hi = min(b1, sym_hi)
                width = ov_hi - ov_lo + 1
                src_shift = ov_lo - sym_lo
                dst_shift = ov_lo - b0
                src_mask = (1 << width) - 1
                terms.append((j, src_mask << src_shift, dst_shift))
            gen_plan.append(terms)

    out_w = out[:, 1:]
    for r0 in range(0, N, chunk):
        r1 = min(r0 + chunk, N)
        m = r1 - r0
        # copy=True guarantees caller's states tensor is never mutated when dtype is already int32
        s = states[r0:r1].to(torch.int32, copy = True).contiguous()
        s.bitwise_and_(mask)
        if K == 8:
            w = s[:, 0::2] | (s[:, 1::2] << 8)
            out_w[r0:r1] = w.to(torch.int16)
        elif K in (1, 2, 4):
            g = 16 // K
            sv = s.view(m, words, g)
            if g == 2:
                w = sv[:, :, 0] | (sv[:, :, 1] << K)
            elif g == 4:
                w = sv[:, :, 0] | (sv[:, :, 1] << 4) | (sv[:, :, 2] << 8) | (sv[:, :, 3] << 12)
            else:
                w = sv[:, :, 0]
                for j in range(1, g):
                    w = w | (sv[:, :, j] << (j * K))
            out_w[r0:r1] = w.to(torch.int16)
        elif use_group16:
            sv = s.view(m, groups, 16)
            dst = out_w[r0:r1].view(m, groups, K)
            for w_idx, terms in enumerate(plan):
                j0, sh0, msk0, dsh0 = terms[0]
                acc = (sv[:, :, j0] & msk0) >> sh0
                if dsh0:
                    acc = acc << dsh0
                for j, sh, msk, dsh in terms[1:]:
                    t = (sv[:, :, j] & msk) >> sh
                    if dsh:
                        t = t << dsh
                    acc = acc | t
                dst[:, :, w_idx] = acc.to(torch.int16)
        else:
            for w_idx, terms in enumerate(gen_plan):
                j0, msk0, dsh0 = terms[0]
                acc = (s[:, j0] & msk0) << dsh0
                for j, msk, dsh in terms[1:]:
                    t = s[:, j] & msk
                    acc = acc | ((t << dsh) if dsh else t)
                out_w[r0:r1, w_idx] = acc.to(torch.int16)
    return out


def _roll_right_into(src: torch.Tensor, dst: torch.Tensor, j: int) -> None:
    """Compute dst = torch.roll(src, +j, dims=1) in-place without allocating a full chunk."""
    dim = src.shape[1]
    j %= dim
    if j == 0:
        dst.copy_(src)
        return
    if j <= dim - j:
        dst[:, j:].copy_(src[:, :dim - j])
        dst[:, :j].copy_(src[:, dim - j:])
    else:
        sp = dim - j
        t = src[:, sp:].clone()
        dst[:, j:].copy_(src[:, :sp])
        dst[:, :j].copy_(t)


def unpack_rows(packed: torch.Tensor, K: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of pack_rows: returns (states (N, dim) int64, scales (N,) float16)."""
    N = packed.shape[0]
    words = packed.shape[1] - 1
    dim = ring_dim(packed.shape[1], K)
    dev = packed.device
    scales = packed[:, 0].contiguous().view(torch.float16)
    states = torch.empty((N, dim), dtype = torch.int64, device = dev)
    if N == 0 or dim == 0:
        return states, scales

    mask = (1 << K) - 1
    n_steps = (15 + K) // K
    chunk = max(1, _UNPACK_CHUNK_ELEMS // max(dim, 1))
    c0 = min(chunk, N)
    use_bd = dim >= n_steps

    if K not in (1, 2, 4, 8):
        bit = torch.arange(dim, dtype = torch.int32, device = dev) * K
        w0 = bit >> 4
        sh0 = bit & 15
    else:
        w0 = sh0 = None

    sym_ext = torch.empty((c0, dim), dtype = torch.uint8, device = dev)
    if use_bd:
        buf_a8 = torch.empty((c0, dim), dtype = torch.uint8, device = dev)
        buf_b8 = torch.empty((c0, dim), dtype = torch.uint8, device = dev)
        buf_a16 = torch.empty((c0, dim), dtype = torch.int16, device = dev)
        buf_b16 = torch.empty((c0, dim), dtype = torch.int16, device = dev)
        buf_i32 = torch.empty((c0, dim), dtype = torch.int32, device = dev)
        # Binary doubling schedule: combine 1 -> 2 -> 4 -> ... symbols in O(log(16/K)) passes
        sched = []
        cur_syms = 1
        while cur_syms < n_steps:
            next_syms = min(cur_syms * 2, n_steps)
            use16 = (next_syms * K > 8) or (cur_syms * K >= 8)
            sched.append((cur_syms, cur_syms * K, use16))
            cur_syms = next_syms
    else:
        buf_a8 = torch.empty((c0, dim), dtype = torch.int64, device = dev)
        buf_b8 = torch.empty((c0, dim), dtype = torch.uint8, device = dev)
        buf_a16 = torch.empty((c0, dim), dtype = torch.int32, device = dev)

    for r0 in range(0, N, chunk):
        r1 = min(r0 + chunk, N)
        m = r1 - r0
        p_chunk = packed[r0:r1, 1:].contiguous()
        cur = p_chunk.view(torch.uint16).to(torch.int32)
        if K == 8:
            sym = p_chunk.view(torch.uint8)
        elif K in (1, 2, 4):
            step = 16 // K
            sym = sym_ext[:m]
            sv = sym.view(m, words, step)
            sv[:, :, 0] = (cur & mask).to(torch.uint8)
            for j in range(1, step):
                sv[:, :, j] = ((cur >> (j * K)) & mask).to(torch.uint8)
        else:
            if words == 1:
                pair = cur | (cur << 16)
            else:
                nxt = torch.empty_like(cur)
                nxt[:, :-1].copy_(cur[:, 1:])
                nxt[:, -1].copy_(cur[:, 0])
                pair = cur | (nxt << 16)
            sym = ((pair[:, w0] >> sh0) & mask).to(torch.uint8)

        if not use_bd:
            acc64 = buf_a8[:m]
            sb = buf_b8[:m]
            sb32 = buf_a16[:m]
            acc64.copy_(sym)
            for j in range(1, n_steps):
                _roll_right_into(sym, sb, j)
                sb32.copy_(sb)
                sb32.bitwise_left_shift_(j * K)
                acc64.bitwise_or_(sb32)
            if (n_steps - 1) * K + K > 16:
                acc64.bitwise_and_(0xFFFF)
            states[r0:r1] = acc64
        elif K == 8:
            s16 = buf_a16[:m]
            p16 = buf_b16[:m]
            s16.copy_(sym)
            _roll_right_into(s16, p16, 1)
            p16.bitwise_left_shift_(8)
            s16.bitwise_or_(p16)
            s32 = buf_i32[:m]
            s32.copy_(s16)
            s32.bitwise_and_(0xFFFF)
            states[r0:r1] = s32
        else:
            a8 = buf_a8[:m]
            b8 = buf_b8[:m]
            a16 = buf_a16[:m]
            b16 = buf_b16[:m]
            a8.copy_(sym)
            in_16 = False
            for roll_j, shift_bits, use16 in sched:
                if not use16:
                    _roll_right_into(a8, b8, roll_j)
                    b8.bitwise_left_shift_(shift_bits)
                    a8.bitwise_or_(b8)
                else:
                    if not in_16:
                        a16.copy_(a8)
                        in_16 = True
                    _roll_right_into(a16, b16, roll_j)
                    b16.bitwise_left_shift_(shift_bits)
                    a16.bitwise_or_(b16)
            if in_16:
                s32 = buf_i32[:m]
                s32.copy_(a16)
                s32.bitwise_and_(0xFFFF)
                states[r0:r1] = s32
            else:
                states[r0:r1] = a8
    return states, scales


def hadamard_rotate(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard transform over the last dimension (a power of two), in the
    butterfly order of the dequant kernel."""
    shape = x.shape
    n = shape[-1]
    if x.numel() == 0:
        return x.clone()
    if n == 1:
        return x.reshape(shape).clone() * (n ** -0.5)

    x2 = x.reshape(-1, n)
    N = x2.shape[0]
    out = torch.empty_like(x2)
    elem = x.element_size()
    chunk = max(1, _HADAMARD_CHUNK_BYTES // (2 * n * elem))
    c0 = min(chunk, N)
    cur = torch.empty((c0, n), dtype = x.dtype, device = x.device)
    nxt = torch.empty_like(cur)
    # Exact +/-1 2x2 Hadamard for stage h=1: only two operands per output so IEEE addition
    # order is identical to the scalar butterfly (bit-exact), while running as contiguous GEMM.
    h2 = torch.tensor([[1, 1], [1, -1]], dtype = x.dtype, device = x.device)
    scale = n ** -0.5

    for r0 in range(0, N, chunk):
        r1 = min(r0 + chunk, N)
        c = r1 - r0
        cur_c = cur[:c]
        nxt_c = nxt[:c]
        torch.mm(x2[r0:r1].reshape(-1, 2), h2, out = cur_c.view(-1, 2))
        if n == 2:
            torch.mul(cur_c, scale, out = out[r0:r1])
            continue
        h = 2
        while h < n:
            g = n // (2 * h)
            cv = cur_c.view(c * g, 2, h)
            nv = nxt_c.view(c * g, 2, h)
            torch.add(cv[:, 0], cv[:, 1], out = nv[:, 0])
            torch.sub(cv[:, 0], cv[:, 1], out = nv[:, 1])
            if 2 * h == n:
                torch.mul(nxt_c, scale, out = out[r0:r1])
            else:
                cur_c, nxt_c = nxt_c, cur_c
            h *= 2
    return out.reshape(shape)


def dequant_rows(
    packed: torch.Tensor,
    K: int,
    codebook: torch.Tensor,
    bias: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    packed: (N, words) int16 rings
    bias: (N, dim) per-ring bias (already gathered per head), n-gram rows
    signs: (N, dim) or (dim,) sign vector of rotated rings, token embedding groups
    """
    states, scales = unpack_rows(packed, K)
    out = codebook[states].float() * scales.float().unsqueeze(1)
    if signs is not None:
        out = hadamard_rotate(out) * signs.float()
    if bias is not None:
        out = out + bias.float()
    return out
