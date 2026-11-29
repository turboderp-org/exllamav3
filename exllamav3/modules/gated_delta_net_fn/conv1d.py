import torch
import torch.nn.functional as F
from ...util.tensor import get_for_device, buffered_arange
from ...ext import exllamav3_ext as ext

# Above this length the triton kernel splits into separate output/state kernels and its launch
# overhead is amortized anyway; the CUDA kernel keeps the conv window in registers per thread
# so it only makes sense for short sequences (decode and SD verification steps)
MAX_CUDA_SEQLEN = 32
MAX_CUDA_K = 16

import triton
import triton.language as tl


@triton.jit(do_not_specialize = ["seq_len"])
def _causal_conv1d_tm_stream_k4_kernel(
    x,
    conv_state,
    slots,
    weight,
    bias,
    out,
    dim: tl.constexpr,
    seq_len,
    state_size: tl.constexpr,
    has_bias: tl.constexpr,
    FUSE_STATE: tl.constexpr,    # True only when grid_s == 1 and not history (no cross-CTA race)
    BLOCK_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Streaming register-shift depthwise conv1d + SiLU for token-major (bsz, seq, dim)
    input/output with conv_kernel_size == 4: reads each element of x exactly once with
    fully coalesced BLOCK_D-wide loads/stores (4x less global memory traffic)."""
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_s = tl.program_id(2)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < dim
    s0 = pid_s * BLOCK_S
    s1 = tl.minimum(s0 + BLOCK_S, seq_len)
    if s0 >= s1:
        return

    w_base = weight + offs_d * 4
    w0 = tl.load(w_base + 0, mask = mask_d, other = 0.0).to(tl.float32)
    w1 = tl.load(w_base + 1, mask = mask_d, other = 0.0).to(tl.float32)
    w2 = tl.load(w_base + 2, mask = mask_d, other = 0.0).to(tl.float32)
    w3 = tl.load(w_base + 3, mask = mask_d, other = 0.0).to(tl.float32)
    if has_bias:
        b = tl.load(bias + offs_d, mask = mask_d, other = 0.0).to(tl.float32)
    else:
        b = tl.zeros((BLOCK_D,), dtype = tl.float32)

    x_b = x + pid_b.to(tl.int64) * seq_len * dim + offs_d
    o_b = out + pid_b.to(tl.int64) * seq_len * dim + offs_d

    if pid_s == 0:
        slot = tl.load(slots + pid_b)
        st_b = conv_state + (slot.to(tl.int64) * dim + offs_d) * state_size
        v0 = tl.load(st_b + 1, mask = mask_d, other = 0.0).to(tl.float32)
        v1 = tl.load(st_b + 2, mask = mask_d, other = 0.0).to(tl.float32)
        v2 = tl.load(st_b + 3, mask = mask_d, other = 0.0).to(tl.float32)
    else:
        v0 = tl.load(x_b + (s0 - 3).to(tl.int64) * dim, mask = mask_d, other = 0.0).to(tl.float32)
        v1 = tl.load(x_b + (s0 - 2).to(tl.int64) * dim, mask = mask_d, other = 0.0).to(tl.float32)
        v2 = tl.load(x_b + (s0 - 1).to(tl.int64) * dim, mask = mask_d, other = 0.0).to(tl.float32)

    s_prev = tl.zeros((BLOCK_D,), dtype = tl.float32)
    for s in range(s0, s1):
        v3 = tl.load(x_b + s.to(tl.int64) * dim, mask = mask_d, other = 0.0).to(tl.float32)
        acc = v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3 + b
        acc = acc * tl.sigmoid(acc)
        tl.store(o_b + s.to(tl.int64) * dim, acc, mask = mask_d)
        s_prev = v0
        v0 = v1
        v1 = v2
        v2 = v3

    if FUSE_STATE:
        slot = tl.load(slots + pid_b)
        st_b = conv_state + (slot.to(tl.int64) * dim + offs_d) * state_size
        tl.store(st_b + 0, s_prev, mask = mask_d)
        tl.store(st_b + 1, v0, mask = mask_d)
        tl.store(st_b + 2, v1, mask = mask_d)
        tl.store(st_b + 3, v2, mask = mask_d)


@triton.jit(do_not_specialize = ["seq_len"])
def _causal_conv1d_update_slotted_kernel(
    x,
    conv_state,
    slots,
    weight,
    bias,
    out,
    dim: tl.constexpr,
    seq_len,             # runtime: chunk length varies per job; only masks and address math
    state_size: tl.constexpr,
    conv_kernel_size: tl.constexpr,
    history: tl.constexpr,
    has_bias: tl.constexpr,
    transpose_output: tl.constexpr,
    token_major: tl.constexpr,   # x is (bsz, seq, dim) instead of (bsz, dim, seq)
    BLOCK_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_STATE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_s = tl.arange(0, BLOCK_S)
    offs_state = tl.arange(0, BLOCK_STATE)

    slot = tl.load(slots + pid_b)
    mask_d = offs_d < dim
    mask_s = offs_s < seq_len
    mask_state = offs_state < state_size
    b64 = pid_b.to(tl.int64)
    st_row = (slot.to(tl.int64) * dim + offs_d[:, None]) * state_size

    acc = tl.zeros((BLOCK_D, BLOCK_S), dtype = tl.float32)

    for k in tl.static_range(conv_kernel_size):
        src_t = offs_s + k + 1
        from_x = src_t >= conv_kernel_size
        x_t = src_t - conv_kernel_size

        state_vals = tl.load(
            conv_state + st_row + src_t[None, :],
            mask = mask_d[:, None] & mask_s[None, :] & (~from_x[None, :]),
            other = 0.0,
        )
        if token_major:
            x_off = (b64 * seq_len + x_t[None, :]) * dim + offs_d[:, None]
        else:
            x_off = (b64 * dim + offs_d[:, None]) * seq_len + x_t[None, :]
        x_vals = tl.load(
            x + x_off,
            mask = mask_d[:, None] & mask_s[None, :] & from_x[None, :],
            other = 0.0,
        ).to(tl.float32)
        vals = tl.where(from_x[None, :], x_vals, state_vals.to(tl.float32))
        w = tl.load(weight + offs_d * conv_kernel_size + k, mask = mask_d, other = 0.0).to(tl.float32)
        acc += vals * w[:, None]

    if has_bias:
        b = tl.load(bias + offs_d, mask = mask_d, other = 0.0).to(tl.float32)
        acc += b[:, None]

    acc = acc * tl.sigmoid(acc)
    if transpose_output:
        tl.store(
            out + (b64 * seq_len + offs_s[None, :]) * dim + offs_d[:, None],
            acc,
            mask = mask_d[:, None] & mask_s[None, :],
        )
    else:
        tl.store(
            out + (b64 * dim + offs_d[:, None]) * seq_len + offs_s[None, :],
            acc,
            mask = mask_d[:, None] & mask_s[None, :],
        )

    history_write_size = tl.where(state_size < conv_kernel_size + seq_len, state_size, conv_kernel_size + seq_len)
    state_write_size = tl.where(history, history_write_size, conv_kernel_size)
    dst_start = tl.where(history, state_size - state_write_size, 0)
    history_src_start = tl.where(conv_kernel_size + seq_len > state_size, conv_kernel_size + seq_len - state_size, 0)
    no_history_start = seq_len
    src_t = tl.where(history, history_src_start + offs_state - dst_start, no_history_start + offs_state)
    valid_state = (offs_state >= dst_start) & (offs_state < dst_start + state_write_size)
    from_x = src_t >= conv_kernel_size
    x_t = src_t - conv_kernel_size
    state_vals = tl.load(
        conv_state + st_row + src_t[None, :],
        mask = mask_d[:, None] & valid_state[None, :] & (src_t[None, :] >= 0) & (~from_x[None, :]),
        other = 0.0,
    )
    if token_major:
        x_off = (b64 * seq_len + x_t[None, :]) * dim + offs_d[:, None]
    else:
        x_off = (b64 * dim + offs_d[:, None]) * seq_len + x_t[None, :]
    x_vals = tl.load(
        x + x_off,
        mask = mask_d[:, None] & valid_state[None, :] & from_x[None, :] & (x_t[None, :] >= 0),
        other = 0.0,
    ).to(tl.float32)
    new_state = tl.where(from_x[None, :], x_vals, state_vals.to(tl.float32))
    tl.store(
        conv_state + st_row + offs_state[None, :],
        new_state,
        mask = mask_d[:, None] & mask_state[None, :] & valid_state[None, :],
    )


@triton.jit(do_not_specialize = ["seq_len"])
def _causal_conv1d_update_slotted_output_kernel(
    x,
    conv_state,
    slots,
    weight,
    bias,
    out,
    dim: tl.constexpr,
    seq_len,             # runtime: chunk length varies per job; only masks and address math
    state_size: tl.constexpr,
    conv_kernel_size: tl.constexpr,
    has_bias: tl.constexpr,
    transpose_output: tl.constexpr,
    token_major: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_s = tl.program_id(2)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)

    mask_d = offs_d < dim
    mask_s = offs_s < seq_len
    b64 = pid_b.to(tl.int64)

    acc = tl.zeros((BLOCK_D, BLOCK_S), dtype = tl.float32)

    if pid_s == 0:
        slot = tl.load(slots + pid_b)
        st_row = (slot.to(tl.int64) * dim + offs_d[:, None]) * state_size
        for k in tl.static_range(conv_kernel_size):
            src_t = offs_s + k + 1
            from_x = src_t >= conv_kernel_size
            x_t = src_t - conv_kernel_size

            state_vals = tl.load(
                conv_state + st_row + src_t[None, :],
                mask = mask_d[:, None] & mask_s[None, :] & (~from_x[None, :]),
                other = 0.0,
            )
            if token_major:
                x_off = (b64 * seq_len + x_t[None, :]) * dim + offs_d[:, None]
            else:
                x_off = (b64 * dim + offs_d[:, None]) * seq_len + x_t[None, :]
            x_vals = tl.load(
                x + x_off,
                mask = mask_d[:, None] & mask_s[None, :] & from_x[None, :],
                other = 0.0,
            ).to(tl.float32)
            vals = tl.where(from_x[None, :], x_vals, state_vals.to(tl.float32))
            w = tl.load(weight + offs_d * conv_kernel_size + k, mask = mask_d, other = 0.0).to(tl.float32)
            acc += vals * w[:, None]
    else:
        for k in tl.static_range(conv_kernel_size):
            x_t = offs_s + (k + 1 - conv_kernel_size)
            if token_major:
                x_off = (b64 * seq_len + x_t[None, :]) * dim + offs_d[:, None]
            else:
                x_off = (b64 * dim + offs_d[:, None]) * seq_len + x_t[None, :]
            vals = tl.load(
                x + x_off,
                mask = mask_d[:, None] & mask_s[None, :],
                other = 0.0,
            ).to(tl.float32)
            w = tl.load(weight + offs_d * conv_kernel_size + k, mask = mask_d, other = 0.0).to(tl.float32)
            acc += vals * w[:, None]

    if has_bias:
        b = tl.load(bias + offs_d, mask = mask_d, other = 0.0).to(tl.float32)
        acc += b[:, None]

    acc = acc * tl.sigmoid(acc)
    if transpose_output:
        tl.store(
            out + (b64 * seq_len + offs_s[None, :]) * dim + offs_d[:, None],
            acc,
            mask = mask_d[:, None] & mask_s[None, :],
        )
    else:
        tl.store(
            out + (b64 * dim + offs_d[:, None]) * seq_len + offs_s[None, :],
            acc,
            mask = mask_d[:, None] & mask_s[None, :],
        )


@triton.jit(do_not_specialize = ["seq_len"])
def _causal_conv1d_update_slotted_state_kernel(
    x,
    conv_state,
    slots,
    dim: tl.constexpr,
    seq_len,             # runtime: chunk length varies per job; only masks and address math
    state_size: tl.constexpr,
    conv_kernel_size: tl.constexpr,
    history: tl.constexpr,
    token_major: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_STATE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_state = tl.arange(0, BLOCK_STATE)

    slot = tl.load(slots + pid_b)
    mask_d = offs_d < dim
    mask_state = offs_state < state_size
    b64 = pid_b.to(tl.int64)
    st_row = (slot.to(tl.int64) * dim + offs_d[:, None]) * state_size

    history_write_size = tl.where(state_size < conv_kernel_size + seq_len, state_size, conv_kernel_size + seq_len)
    state_write_size = tl.where(history, history_write_size, conv_kernel_size)
    dst_start = tl.where(history, state_size - state_write_size, 0)
    history_src_start = tl.where(conv_kernel_size + seq_len > state_size, conv_kernel_size + seq_len - state_size, 0)
    no_history_start = seq_len
    src_t = tl.where(history, history_src_start + offs_state - dst_start, no_history_start + offs_state)
    valid_state = (offs_state >= dst_start) & (offs_state < dst_start + state_write_size)
    from_x = src_t >= conv_kernel_size
    x_t = src_t - conv_kernel_size
    if (not history) and (seq_len >= conv_kernel_size):
        if token_major:
            x_off = (b64 * seq_len + x_t[None, :]) * dim + offs_d[:, None]
        else:
            x_off = (b64 * dim + offs_d[:, None]) * seq_len + x_t[None, :]
        new_state = tl.load(
            x + x_off,
            mask = mask_d[:, None] & valid_state[None, :],
            other = 0.0,
        ).to(tl.float32)
    else:
        state_vals = tl.load(
            conv_state + st_row + src_t[None, :],
            mask = mask_d[:, None] & valid_state[None, :] & (src_t[None, :] >= 0) & (~from_x[None, :]),
            other = 0.0,
        )
        if token_major:
            x_off = (b64 * seq_len + x_t[None, :]) * dim + offs_d[:, None]
        else:
            x_off = (b64 * dim + offs_d[:, None]) * seq_len + x_t[None, :]
        x_vals = tl.load(
            x + x_off,
            mask = mask_d[:, None] & valid_state[None, :] & from_x[None, :] & (x_t[None, :] >= 0),
            other = 0.0,
        ).to(tl.float32)
        new_state = tl.where(from_x[None, :], x_vals, state_vals.to(tl.float32))
    tl.store(
        conv_state + st_row + offs_state[None, :],
        new_state,
        mask = mask_d[:, None] & mask_state[None, :] & valid_state[None, :],
    )


def causal_conv1d_update_slotted_triton(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    slots: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    transpose_output: bool = False,
    history: bool = False,
    token_major: bool = False,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    token_major: x is (bsz, seq, dim), e.g. a projection output read in place, instead of the
    (bsz, dim, seq) layout; any float dtype (values are widened to fp32 in the kernel, so an
    fp16 projection needs no bf16 copy). out_dtype defaults to x's dtype.
    """
    if not x.is_cuda:
        raise RuntimeError("causal_conv1d_update_slotted_triton requires CUDA tensors")
    if not x.is_contiguous() or not conv_state.is_contiguous() or not weight.is_contiguous():
        raise RuntimeError("causal_conv1d_update_slotted_triton requires contiguous x, conv_state, and weight")
    if conv_state.device != x.device:
        raise RuntimeError(f"conv_state is on {conv_state.device}, expected {x.device}")
    if slots.device != x.device:
        raise RuntimeError(f"slots is on {slots.device}, expected {x.device}")
    if weight.device != x.device:
        raise RuntimeError(f"weight is on {weight.device}, expected {x.device}")
    if bias is not None and bias.device != x.device:
        raise RuntimeError(f"bias is on {bias.device}, expected {x.device}")

    if token_major:
        bsz, seq_len, dim = x.shape
    else:
        bsz, dim, seq_len = x.shape
    state_size = conv_state.shape[-1]
    conv_kernel_size = weight.shape[-1]
    if slots.shape != (bsz,):
        raise ValueError("slots must be [bsz]")
    if conv_state.dim() != 3 or conv_state.size(1) != dim:
        raise ValueError("conv_state must be [num_slots, dim, state_size]")
    if weight.shape[0] != dim:
        raise ValueError("weight must be [dim, conv_kernel_size]")
    if bias is not None and bias.shape != (dim,):
        raise ValueError("bias must be [dim]")
    if conv_kernel_size > 16:
        raise ValueError("causal_conv1d_update_slotted_triton supports conv_kernel_size <= 16")
    if state_size < conv_kernel_size:
        raise ValueError("conv_state must have at least conv_kernel_size entries")
    out_shape = (bsz, seq_len, dim) if transpose_output else (bsz, dim, seq_len)
    out = torch.empty(out_shape, dtype = out_dtype or x.dtype, device = x.device)
    block_state = triton.next_power_of_2(state_size)

    with torch.cuda.device(x.device):
        if seq_len > 256 and token_major and transpose_output and conv_kernel_size == 4:
            # Streaming register-shift fast path: reads x once with coalesced BLOCK_D loads/stores
            block_d = 256 if dim >= 256 else max(32, triton.next_power_of_2(dim))
            block_s = 64
            n_s = triton.cdiv(seq_len, block_s)
            _causal_conv1d_tm_stream_k4_kernel[(bsz, triton.cdiv(dim, block_d), n_s)](
                x,
                conv_state,
                slots,
                weight,
                bias if bias is not None else weight,
                out,
                dim,
                seq_len,
                state_size,
                bias is not None,
                FUSE_STATE = False,
                BLOCK_D = block_d,
                BLOCK_S = block_s,
                num_warps = 4,
            )
            state_bd = 64
            _causal_conv1d_update_slotted_state_kernel[(bsz, triton.cdiv(dim, state_bd))](
                x,
                conv_state,
                slots,
                dim,
                seq_len,
                state_size,
                conv_kernel_size,
                history,
                token_major,
                BLOCK_D = state_bd,
                BLOCK_STATE = block_state,
                num_warps = 4,
            )
        elif seq_len <= 256:
            block_d = 64 if token_major else 32
            block_s = triton.next_power_of_2(seq_len)
            grid = (bsz, triton.cdiv(dim, block_d))
            _causal_conv1d_update_slotted_kernel[grid](
                x,
                conv_state,
                slots,
                weight,
                bias if bias is not None else weight,
                out,
                dim,
                seq_len,
                state_size,
                conv_kernel_size,
                history,
                bias is not None,
                transpose_output,
                token_major,
                BLOCK_D = block_d,
                BLOCK_S = block_s,
                BLOCK_STATE = block_state,
                num_warps = 4,
            )
        else:
            block_d = 64 if token_major else 32
            block_s = 64 if token_major else 256
            output_grid = (bsz, triton.cdiv(dim, block_d), triton.cdiv(seq_len, block_s))
            _causal_conv1d_update_slotted_output_kernel[output_grid](
                x,
                conv_state,
                slots,
                weight,
                bias if bias is not None else weight,
                out,
                dim,
                seq_len,
                state_size,
                conv_kernel_size,
                bias is not None,
                transpose_output,
                token_major,
                BLOCK_D = block_d,
                BLOCK_S = block_s,
                num_warps = 4,
            )
            state_bd = 64 if token_major else 32
            state_grid = (bsz, triton.cdiv(dim, state_bd))
            _causal_conv1d_update_slotted_state_kernel[state_grid](
                x,
                conv_state,
                slots,
                dim,
                seq_len,
                state_size,
                conv_kernel_size,
                history,
                token_major,
                BLOCK_D = state_bd,
                BLOCK_STATE = block_state,
                num_warps = 4,
            )
    return out


def causal_conv1d_update_function_torch(
    x,
    conv_state,
    weight,
    bias = None,
    history: bool = False,
):
    bsz, dim, seq_len = x.shape
    state_size = conv_state.shape[-1]
    conv_kernel_size = weight.shape[-1]

    y = torch.cat([conv_state[:, :, :conv_kernel_size], x], dim = -1).to(weight.dtype)
    if history:
        write_size = min(state_size, y.shape[-1])
        conv_state[:, :, -write_size:].copy_(y[:, :, -write_size:])
    else:
        conv_state[:, :, :conv_kernel_size].copy_(y[:, :, -conv_kernel_size:])
    y = F.conv1d(y, weight.unsqueeze(1), bias, padding = 0, groups = dim)
    y = F.silu(y[:, :, -seq_len:])
    y = y.to(x.dtype)
    return y


def causal_conv1d_update(
    mixed_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_slots: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv1d_bias: torch.Tensor,
    history: bool = False,
    params: dict = None,
    token_major: bool = False,
    incremental: bool = False,
):
    """
    token_major: mixed_qkv is the (bsz, seqlen, dim) projection output (fp16/bf16/fp32) read
    in place by the Triton kernel; output is (bsz, seqlen, dim) bf16 either way.
    incremental: a later step of a history pass fed one step at a time (the window is the tail of
    the ring, see conv1d_update_kernel); CUDA path only
    """
    if token_major:
        bsz, seqlen, dim = mixed_qkv.shape
    else:
        bsz, dim, seqlen = mixed_qkv.shape

    if params is None:
        params = {}

    if conv_state is None:
        assert not history
        conv_state = torch.zeros((bsz, dim, conv1d_weight.shape[-1]), dtype = torch.bfloat16, device = mixed_qkv.device)
        dummy_slots = True
    else:
        dummy_slots = False

    if (
        not token_major and
        mixed_qkv.is_cuda and
        seqlen <= MAX_CUDA_SEQLEN and
        conv1d_weight.shape[-1] <= MAX_CUDA_K and
        mixed_qkv.dtype == torch.bfloat16 and
        conv_state.dtype == torch.bfloat16 and
        conv1d_weight.dtype == torch.bfloat16 and
        (conv1d_bias is None or conv1d_bias.dtype == torch.bfloat16)
    ):
        out = torch.empty((bsz, seqlen, dim), dtype = torch.bfloat16, device = mixed_qkv.device)
        ext.cuda_causal_conv1d_update(
            mixed_qkv,
            conv_state,
            None if dummy_slots else recurrent_slots,
            conv1d_weight,
            conv1d_bias,
            out,
            True,
            history,
            incremental,
        )
        return out

    assert not incremental, "incremental conv steps need the CUDA conv kernel (bf16, channel-major, short)"
    if dummy_slots:
        recurrent_slots = buffered_arange(bsz, mixed_qkv.device)
    mixed_qkv = causal_conv1d_update_slotted_triton(
        mixed_qkv,
        conv_state,
        recurrent_slots,
        conv1d_weight,
        conv1d_bias,
        transpose_output = True,
        history = history,
        token_major = token_major,
        out_dtype = torch.bfloat16,
    )

    return mixed_qkv
