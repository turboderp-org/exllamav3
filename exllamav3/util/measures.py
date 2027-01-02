import itertools

import torch
import torch.nn.functional as F

import triton
import triton.language as tl


_CHUNK_ELEMS_SQNR = 8 * 1024 * 1024
_CHUNK_ELEMS_COS = 4 * 1024 * 1024
_CHUNK_ELEMS_LOGITS_CPU = 32 * 1024 * 1024
_CHUNK_ELEMS_LOGITS_CUDA = 8 * 1024 * 1024


def _iter_row_slices(t: torch.Tensor, max_elems: int):
    width = t.shape[-1]
    chunk_rows = max(1, max_elems // max(width, 1))
    if t.dim() == 2:
        for r0 in range(0, t.shape[0], chunk_rows):
            yield t[r0 : r0 + chunk_rows]
    elif t.dim() == 1:
        yield t.unsqueeze(0)
    elif t.is_contiguous() or (t.dim() == 3 and t.shape[0] == 1):
        flat = t[0] if (t.dim() == 3 and t.shape[0] == 1) else t.reshape(-1, width)
        for r0 in range(0, flat.shape[0], chunk_rows):
            yield flat[r0 : r0 + chunk_rows]
    else:
        lead = t.shape[:-1]
        rows_per_lead = lead[-1]
        for idx in itertools.product(*(range(d) for d in lead[:-1])):
            sub = t[idx]
            for r0 in range(0, rows_per_lead, chunk_rows):
                yield sub[r0 : r0 + chunk_rows]


def _iter_paired_row_slices(a: torch.Tensor, b: torch.Tensor, max_elems: int):
    width = a.shape[-1]
    chunk_rows = max(1, max_elems // max(width, 1))
    if a.dim() == 2:
        for r0 in range(0, a.shape[0], chunk_rows):
            yield a[r0 : r0 + chunk_rows], b[r0 : r0 + chunk_rows]
    elif a.dim() == 1:
        yield a.unsqueeze(0), b.unsqueeze(0)
    elif (a.is_contiguous() and b.is_contiguous()) or (a.dim() == 3 and a.shape[0] == 1):
        fa = a[0] if (a.dim() == 3 and a.shape[0] == 1) else a.reshape(-1, width)
        fb = b[0] if (b.dim() == 3 and b.shape[0] == 1) else b.reshape(-1, width)
        for r0 in range(0, fa.shape[0], chunk_rows):
            yield fa[r0 : r0 + chunk_rows], fb[r0 : r0 + chunk_rows]
    else:
        lead = a.shape[:-1]
        rows_per_lead = lead[-1]
        for idx in itertools.product(*(range(d) for d in lead[:-1])):
            sa, sb = a[idx], b[idx]
            for r0 in range(0, rows_per_lead, chunk_rows):
                yield sa[r0 : r0 + chunk_rows], sb[r0 : r0 + chunk_rows]


def sqnr(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8):
    compute_dtype = torch.float64 if (a.dtype == torch.float64 or b.dtype == torch.float64) else torch.float32
    total = 0.0
    rows = 0
    for sa, sb in _iter_paired_row_slices(a, b, _CHUNK_ELEMS_SQNR):
        ca = sa.to(compute_dtype)
        cb = sb.to(compute_dtype)
        diff = ca - cb
        del ca
        diff.mul_(diff)
        noise_power = diff.sum(dim = 1) + eps
        del diff
        if cb.data_ptr() == sb.data_ptr():
            cb = cb * cb
        else:
            cb.mul_(cb)
        signal_power = cb.sum(dim = 1)
        del cb
        total += (10.0 * torch.log10(signal_power / noise_power)).sum(dtype = torch.float64).item()
        rows += signal_power.shape[0]
    return total / rows if rows > 0 else 0.0  # dB


def cosine_error(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8):
    compute_dtype = torch.float64 if (a.dtype == torch.float64 or b.dtype == torch.float64) else torch.float32
    max_elems = _CHUNK_ELEMS_COS
    cos_sum = 0.0
    rows = 0
    for sa, sb in _iter_paired_row_slices(a, b, max_elems):
        ca = sa.to(compute_dtype)
        cb = sb.to(compute_dtype)
        cos_sum += F.cosine_similarity(ca, cb, dim = 1, eps = eps).sum(dtype = torch.float64).item()
        rows += ca.shape[0]
    return 1.0 - (cos_sum / rows) if rows > 0 else 0.0


@triton.jit
def _target_logprob_partial_kernel(
    logits,
    target_ids,
    partial_max,
    partial_sum,
    partial_target,
    row_stride: tl.constexpr,
    vocab_stride: tl.constexpr,
    vocab_size: tl.constexpr,
    num_blocks: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(0)
    pid_block = tl.program_id(1)

    offs = pid_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < vocab_size
    row_base = pid_row.to(tl.int64) * row_stride
    vocab_offs = offs.to(tl.int64) * vocab_stride
    vals = tl.load(logits + row_base + vocab_offs, mask = mask, other = -float("inf")).to(tl.float32)

    block_max = tl.max(vals, axis = 0)
    block_sum = tl.sum(tl.exp(vals - block_max), axis = 0)

    target = tl.load(target_ids + pid_row)
    target_in_block = (target >= pid_block * BLOCK_SIZE) & (target < (pid_block + 1) * BLOCK_SIZE) & (target < vocab_size)
    target_val = tl.load(logits + row_base + target.to(tl.int64) * vocab_stride, mask = target_in_block, other = -float("inf")).to(tl.float32)

    out_idx = pid_row.to(tl.int64) * num_blocks + pid_block
    tl.store(partial_max + out_idx, block_max)
    tl.store(partial_sum + out_idx, block_sum)
    tl.store(partial_target + out_idx, target_val)


def _target_log_probs_torch(logits: torch.Tensor, target_ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    tgt = target_ids.to(device = logits.device).flatten()
    num_rows = tgt.numel()
    out = torch.empty((num_rows,), dtype = torch.float32, device = logits.device)
    if num_rows == 0 or vocab_size == 0:
        return out
    max_elems = _CHUNK_ELEMS_LOGITS_CUDA if logits.is_cuda else _CHUNK_ELEMS_LOGITS_CPU
    r0 = 0
    for s in _iter_row_slices(logits, max_elems):
        n = s.shape[0]
        chunk = (s if s.shape[-1] == vocab_size else s[..., :vocab_size]).float()
        lp = F.log_softmax(chunk, dim = -1)
        t_chunk = tgt[r0 : r0 + n].unsqueeze(-1)
        out[r0 : r0 + n] = lp.gather(-1, t_chunk).squeeze(-1)
        r0 += n
    return out


def _flatten_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.dim() == 3 and logits.shape[0] == 1:
        return logits[0]
    elif logits.dim() == 2:
        return logits
    else:
        return logits.flatten(0, -2)


def compute_target_log_probs(logits: torch.Tensor, target_ids: torch.Tensor, vocab_size: int, block_size: int = 1024) -> torch.Tensor:
    """
    Compute log_softmax(logits)[target_ids] without materializing full-vocab FP32 log-probs.
    The Triton path stores only [tokens, ceil(vocab / block_size)] partial reductions.
    """

    if not logits.is_cuda:
        return _target_log_probs_torch(logits, target_ids.to(logits.device), vocab_size)

    logits_2d = _flatten_logits(logits)

    assert logits_2d.shape[-1] >= vocab_size
    target_ids = target_ids.to(device = logits.device).flatten()
    num_rows = logits_2d.shape[0]
    assert target_ids.numel() == num_rows

    num_blocks = triton.cdiv(vocab_size, block_size)
    partial_shape = (num_rows, num_blocks)
    partial_max = torch.empty(partial_shape, dtype = torch.float32, device = logits.device)
    partial_sum = torch.empty(partial_shape, dtype = torch.float32, device = logits.device)
    partial_target = torch.empty(partial_shape, dtype = torch.float32, device = logits.device)

    with torch.cuda.device(logits.device):
        _target_logprob_partial_kernel[(num_rows, num_blocks)](
            logits_2d,
            target_ids,
            partial_max,
            partial_sum,
            partial_target,
            logits_2d.stride(0),
            logits_2d.stride(1),
            vocab_size,
            num_blocks,
            block_size,
            num_warps = 4,
        )

    row_max = partial_max.max(dim = 1).values
    row_sum = (partial_sum * torch.exp(partial_max - row_max[:, None])).sum(dim = 1)
    target_logits = partial_target.max(dim = 1).values
    return target_logits - row_max - torch.log(row_sum)


@triton.jit
def _kl_div_stats_kernel(
    input_logits,
    target_logits,
    partial_input_max,
    partial_input_sum,
    partial_target_max,
    partial_target_sum,
    input_row_stride: tl.constexpr,
    input_vocab_stride: tl.constexpr,
    target_row_stride: tl.constexpr,
    target_vocab_stride: tl.constexpr,
    vocab_size: tl.constexpr,
    num_blocks: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(0)
    pid_block = tl.program_id(1)

    offs = pid_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < vocab_size

    input_vals = tl.load(
        input_logits + pid_row.to(tl.int64) * input_row_stride + offs.to(tl.int64) * input_vocab_stride,
        mask = mask,
        other = -float("inf")
    ).to(tl.float32)
    target_vals = tl.load(
        target_logits + pid_row.to(tl.int64) * target_row_stride + offs.to(tl.int64) * target_vocab_stride,
        mask = mask,
        other = -float("inf")
    ).to(tl.float32)

    input_max = tl.max(input_vals, axis = 0)
    target_max = tl.max(target_vals, axis = 0)

    out_idx = pid_row.to(tl.int64) * num_blocks + pid_block
    tl.store(partial_input_max + out_idx, input_max)
    tl.store(partial_input_sum + out_idx, tl.sum(tl.exp(input_vals - input_max), axis = 0))
    tl.store(partial_target_max + out_idx, target_max)
    tl.store(partial_target_sum + out_idx, tl.sum(tl.exp(target_vals - target_max), axis = 0))


@triton.jit
def _kl_div_partial_kernel(
    input_logits,
    target_logits,
    input_log_z,
    target_log_z,
    partial_kl,
    input_row_stride: tl.constexpr,
    input_vocab_stride: tl.constexpr,
    target_row_stride: tl.constexpr,
    target_vocab_stride: tl.constexpr,
    vocab_size: tl.constexpr,
    num_blocks: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(0)
    pid_block = tl.program_id(1)

    offs = pid_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < vocab_size

    input_vals = tl.load(
        input_logits + pid_row.to(tl.int64) * input_row_stride + offs.to(tl.int64) * input_vocab_stride,
        mask = mask,
        other = -float("inf")
    ).to(tl.float32)
    target_vals = tl.load(
        target_logits + pid_row.to(tl.int64) * target_row_stride + offs.to(tl.int64) * target_vocab_stride,
        mask = mask,
        other = -float("inf")
    ).to(tl.float32)

    input_lz = tl.load(input_log_z + pid_row)
    target_lz = tl.load(target_log_z + pid_row)
    target_log_probs = target_vals - target_lz
    target_probs = tl.exp(target_log_probs)
    input_log_probs = input_vals - input_lz
    kl_vals = target_probs * (target_log_probs - input_log_probs)
    kl_vals = tl.where(mask, kl_vals, 0.0)

    tl.store(partial_kl + pid_row.to(tl.int64) * num_blocks + pid_block, tl.sum(kl_vals, axis = 0))


def _kl_div_torch(input_logits: torch.Tensor, target_logits: torch.Tensor, vocab_size: int) -> torch.Tensor:
    num_rows = 1
    for d in input_logits.shape[:-1]:
        num_rows *= d
    out = torch.empty((num_rows,), dtype = torch.float32, device = input_logits.device)
    if num_rows == 0 or vocab_size == 0:
        return out
    max_elems = _CHUNK_ELEMS_LOGITS_CUDA if input_logits.is_cuda else _CHUNK_ELEMS_LOGITS_CPU
    r0 = 0
    for s_in, s_tgt in _iter_paired_row_slices(input_logits, target_logits, max_elems):
        n = s_in.shape[0]
        c_in = (s_in if s_in.shape[-1] == vocab_size else s_in[..., :vocab_size]).float()
        input_log_probs = F.log_softmax(c_in, dim = -1)
        del c_in
        c_tgt = (s_tgt if s_tgt.shape[-1] == vocab_size else s_tgt[..., :vocab_size]).float()
        target_probs = F.softmax(c_tgt, dim = -1)
        del c_tgt
        out[r0 : r0 + n] = F.kl_div(input_log_probs, target_probs, reduction = "none").sum(dim = -1)
        r0 += n
    return out


def compute_kl_div(
    input_logits: torch.Tensor,
    target_logits: torch.Tensor,
    vocab_size: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    Compute per-row KL(softmax(target_logits) || softmax(input_logits)).
    This matches F.kl_div(log_softmax(input_logits), softmax(target_logits), reduction="none").sum(-1)
    while avoiding full-vocab FP32 probability/log-prob tensors on CUDA.
    """

    if not input_logits.is_cuda or not target_logits.is_cuda:
        return _kl_div_torch(input_logits, target_logits, vocab_size)
    if target_logits.device != input_logits.device:
        raise ValueError("input_logits and target_logits must be on the same CUDA device")

    input_logits_2d = _flatten_logits(input_logits)
    target_logits_2d = _flatten_logits(target_logits)
    assert input_logits_2d.shape[0] == target_logits_2d.shape[0]
    assert input_logits_2d.shape[-1] >= vocab_size
    assert target_logits_2d.shape[-1] >= vocab_size

    num_rows = input_logits_2d.shape[0]
    num_blocks = triton.cdiv(vocab_size, block_size)
    partial_shape = (num_rows, num_blocks)
    partial_input_max = torch.empty(partial_shape, dtype = torch.float32, device = input_logits.device)
    partial_input_sum = torch.empty(partial_shape, dtype = torch.float32, device = input_logits.device)
    partial_target_max = torch.empty(partial_shape, dtype = torch.float32, device = input_logits.device)
    partial_target_sum = torch.empty(partial_shape, dtype = torch.float32, device = input_logits.device)

    with torch.cuda.device(input_logits.device):
        _kl_div_stats_kernel[(num_rows, num_blocks)](
            input_logits_2d,
            target_logits_2d,
            partial_input_max,
            partial_input_sum,
            partial_target_max,
            partial_target_sum,
            input_logits_2d.stride(0),
            input_logits_2d.stride(1),
            target_logits_2d.stride(0),
            target_logits_2d.stride(1),
            vocab_size,
            num_blocks,
            block_size,
            num_warps = 4,
        )

    input_max = partial_input_max.max(dim = 1).values
    target_max = partial_target_max.max(dim = 1).values
    input_log_z = input_max + torch.log((partial_input_sum * torch.exp(partial_input_max - input_max[:, None])).sum(dim = 1))
    target_log_z = target_max + torch.log((partial_target_sum * torch.exp(partial_target_max - target_max[:, None])).sum(dim = 1))

    partial_kl = torch.empty(partial_shape, dtype = torch.float32, device = input_logits.device)
    with torch.cuda.device(input_logits.device):
        _kl_div_partial_kernel[(num_rows, num_blocks)](
            input_logits_2d,
            target_logits_2d,
            input_log_z,
            target_log_z,
            partial_kl,
            input_logits_2d.stride(0),
            input_logits_2d.stride(1),
            target_logits_2d.stride(0),
            target_logits_2d.stride(1),
            vocab_size,
            num_blocks,
            block_size,
            num_warps = 4,
        )

    return partial_kl.sum(dim = 1)
