"""Reference bit-layout and signed-linear codec for packed GDN and KDA recurrent states.

Bit packing and level conversion are implemented here independently of production code. The reference
packs into 64-bit windows where production packs 32-bit words.

Also provides gdn_layer_module(), a minimal GDN layer module for cache and rewind tests.
"""

from types import SimpleNamespace

import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.util.hadamard import get_hadamard_dt

K_SLICE_SIZE = ext.GDN_K_SLICE_SIZE
WORD_BYTES = ext.GDN_PACKING_WORD_BYTES
MIN_SUPPORTED_STATE_BITS = min(ext.GDN_SUPPORTED_STATE_BITS)
MAX_SUPPORTED_STATE_BITS = max(ext.GDN_SUPPORTED_STATE_BITS)


def rotate32(x: torch.Tensor) -> torch.Tensor:
    # The packed codec is pinned to normalized Sylvester H32.
    slices = x.reshape(*x.shape[:-1], x.shape[-1] // K_SLICE_SIZE, K_SLICE_SIZE)
    return (slices @ get_hadamard_dt(K_SLICE_SIZE, x.device, torch.float, K_SLICE_SIZE ** -0.5)).reshape(*x.shape)


def rotate_state(state: torch.Tensor) -> torch.Tensor:
    return rotate32(state.movedim(-2, -1)).movedim(-2, -1)


def signed_levels(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Decode unsigned code words as signed levels (signed code / bound). Valid code words map to [-1, 1]."""
    bound = (1 << (bits - 1)) - 1
    sign_bit = 1 << (bits - 1)
    raw = codes & ((1 << bits) - 1)
    signed = torch.where(raw >= sign_bit, raw - (1 << bits), raw)
    return signed.float() / bound


def quantize_pool(state: torch.Tensor, bits: int, rotate_h32: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack dense state [rows, 1, nv, dk, dv] into bytes [rows, 1, nv, dk/32, bits, dv, word_bytes] and fp16
    scales [rows, 1, nv, dk/32, dv].

    With rotate_h32, each 32-element k slice is H32-rotated before packing."""
    rows, _, num_v_heads, k_head_dim, v_head_dim = state.shape
    num_k_slices = k_head_dim // K_SLICE_SIZE
    bound = (1 << (bits - 1)) - 1
    slices = (rotate_state(state) if rotate_h32 else state).float()
    slices = slices.view(rows, 1, num_v_heads, num_k_slices, K_SLICE_SIZE, v_head_dim)
    magnitudes = slices.abs()
    scale_fp16 = magnitudes.amax(dim = -2, keepdim = True).half()
    valid_scale = scale_fp16 > 0
    quantization_scale = torch.where(valid_scale, bound / scale_fp16.float(), 0.0)
    peak_index = magnitudes.argmax(dim = -2, keepdim = True)
    peak_code = torch.where(slices.gather(-2, peak_index) < 0, -bound, bound)
    codes = (slices * quantization_scale).round().clamp(-bound, bound).to(torch.int64)
    codes.scatter_(-2, peak_index, torch.where(valid_scale, peak_code, 0))
    scales = scale_fp16.squeeze(-2).contiguous()
    packed_bytes = _pack_row(codes.reshape(rows, num_v_heads, k_head_dim, v_head_dim), bits)
    bytes_view = packed_bytes.view(rows, num_v_heads, v_head_dim, num_k_slices, bits, WORD_BYTES)
    return bytes_view.permute(0, 1, 3, 4, 2, 5).unsqueeze(1).contiguous(), scales


def dequantize_pool(packed_values: torch.Tensor, scales: torch.Tensor, bits: int,
                    rotate_h32: bool = True) -> torch.Tensor:
    """Unpack packed bytes and scales back to dense state [rows, 1, nv, dk, dv].

    With rotate_h32, undoes the per-slice H32 rotation."""
    rows, _, num_v_heads, num_slices, num_words, v_head_dim, word_bytes = packed_values.shape
    assert num_words == bits and word_bytes == WORD_BYTES
    k_head_dim = num_slices * K_SLICE_SIZE
    packed_bytes = packed_values.squeeze(1).permute(0, 1, 4, 2, 3, 5).reshape(
        rows, num_v_heads, v_head_dim, num_slices * num_words * word_bytes
    ).contiguous()
    codes = _unpack_row(packed_bytes, bits)
    slices = codes.reshape(rows, 1, num_v_heads, num_slices, K_SLICE_SIZE, v_head_dim)
    slice_values = signed_levels(slices, bits) * scales.float().unsqueeze(-2)
    decoded = slice_values.reshape(rows, 1, num_v_heads, k_head_dim, v_head_dim)
    return rotate_state(decoded) if rotate_h32 else decoded


def _pack_row(codes: torch.Tensor, bits: int) -> torch.Tensor:
    rows, num_v_heads, k_head_dim, v_head_dim = codes.shape
    num_windows = (k_head_dim * bits + 63) // 64
    windows = torch.zeros(rows, num_v_heads, v_head_dim, num_windows, dtype = torch.int64, device = codes.device)
    code_mask = (1 << bits) - 1
    for value_index in range(k_head_dim):
        windex, offset = divmod(value_index * bits, 64)
        code = codes[:, :, value_index, :].to(torch.int64) & code_mask
        windows[:, :, :, windex] = windows[:, :, :, windex] | (code << offset)
        if offset + bits > 64:
            windows[:, :, :, windex + 1] = windows[:, :, :, windex + 1] | (code >> (64 - offset))
    return windows.view(torch.int8)[..., :k_head_dim * bits // 8].contiguous()


def _unpack_row(packed_values: torch.Tensor, bits: int) -> torch.Tensor:
    """Read unsigned codes [rows, nv, dk, dv] from packed bytes. Rows go through int64 windows zero-padded to whole 8-byte windows."""
    rows, num_v_heads, v_head_dim, packed_bytes = packed_values.shape
    k_head_dim = packed_bytes * 8 // bits
    num_windows = (k_head_dim * bits + 63) // 64
    padded = torch.zeros(
        rows, num_v_heads, v_head_dim, num_windows * 8, dtype = torch.int8, device = packed_values.device
    )
    padded[..., :packed_bytes] = packed_values
    windows = padded.contiguous().view(torch.int64)
    unpacked = torch.zeros(
        rows, num_v_heads, k_head_dim, v_head_dim, dtype = torch.int64, device = packed_values.device
    )
    code_mask = (1 << bits) - 1
    for value_index in range(k_head_dim):
        windex, offset = divmod(value_index * bits, 64)
        code = windows[:, :, :, windex] >> offset
        if offset + bits > 64:
            code &= (1 << (64 - offset)) - 1
            code |= windows[:, :, :, windex + 1] << (64 - offset)
        unpacked[:, :, value_index, :] = code & code_mask
    return unpacked


def gdn_layer_module(num_k_heads, num_v_heads, k_head_dim, v_head_dim, conv_kernel_size = 4,
                     fdim_qkv = None, mamba2 = False, **extra):
    """Minimal GDN layer module. fdim_qkv defaults to 2 * num_k_heads * k_head_dim +
    num_v_heads * v_head_dim; extra attributes are copied."""
    if fdim_qkv is None:
        fdim_qkv = 2 * num_k_heads * k_head_dim + num_v_heads * v_head_dim
    return SimpleNamespace(fdim_qkv = fdim_qkv, conv_kernel_size = conv_kernel_size,
                           num_k_heads = num_k_heads, num_v_heads = num_v_heads,
                           k_head_dim = k_head_dim, v_head_dim = v_head_dim,
                           mamba2 = mamba2, **extra)
