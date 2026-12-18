"""
Gated delta rule kernels against a step-by-step fp32 torch recurrence (l2-normalized q / k, exp gates, GQA over
v heads): the CUDA recurrent kernel (ext.cuda_recurrent_gated_delta_rule over a row-indexed state pool; a
speculative pass -- history -- reads each row's initial state from slots_in, writes slots and leaves slots_in
untouched) and the vendored fla chunked prefill kernel (exllamav3.vendor.fla.chunk_gated_delta_rule), plus
bit-reproducibility of the CUDA kernel and the rewind replay (ext.batched_scan_replay), which must reproduce the
kernel's own state after the accepted prefix of a speculative pass bit for bit.

The packed state conversion kernel is checked against an independent reference codec. The packed CUDA scan is
checked for parity with the fp32 torch recurrence. Packed replay must match the kernel's own state and scales
bit for bit.
"""
import re
from typing import NamedTuple

import pytest
import torch

from exllamav3.cache.cache import (
    DEFAULT_STATE_FORMAT, FP32_STATE_FORMAT, FP16_STATE_FORMAT, RecurrentState, is_packed_state_format,
)
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.gated_delta_net_fn.gated_delta_rule import gated_delta_rule_fn
from testlib.gdn import (
    MIN_SUPPORTED_STATE_BITS, MAX_SUPPORTED_STATE_BITS, WORD_BYTES, dequantize_pool, quantize_pool, rotate32,
)

REC_GDN, REC_KDA = ext.REC_GDN, ext.REC_KDA


def _l2norm(x: torch.Tensor, eps: float = 1e-6):
    return x * torch.rsqrt((x * x).sum(dim = -1, keepdim = True) + eps)


def _torch_gated_delta_rule(
    mixed_qkv: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    recurrent_state: torch.Tensor,
    slots: torch.Tensor | None,
    history: bool,
    num_k_heads: int,
    num_v_heads: int,
    k_head_dim: int,
    v_head_dim: int,
    rotate_qk: bool = False,
):
    bsz, seqlen, _ = mixed_qkv.shape
    group = num_v_heads // num_k_heads
    k_dim = num_k_heads * k_head_dim
    v_dim = num_v_heads * v_head_dim
    scale = k_head_dim ** -0.5

    q, k, v = torch.split(mixed_qkv, [k_dim, k_dim, v_dim], dim = -1)
    q = _l2norm(q.float().view(bsz, seqlen, num_k_heads, k_head_dim))
    k = _l2norm(k.float().view(bsz, seqlen, num_k_heads, k_head_dim))
    if rotate_qk:
        q = rotate32(q)
        k = rotate32(k)
    v = v.float().view(bsz, seqlen, num_v_heads, v_head_dim)
    channelwise_g = g.dim() == 4
    g = g.float().exp()
    beta = beta.float()

    out = torch.empty((bsz, seqlen, num_v_heads, v_head_dim), dtype = torch.bfloat16, device = mixed_qkv.device)
    state_out = recurrent_state.clone()

    for bi in range(bsz):
        slot = int(slots[bi].item()) if slots is not None else bi
        # A speculative pass starts from the base row (slots_in = slot + 1 here) and leaves it as is
        state = state_out[slot + 1 if history else slot, 0].clone()

        for t in range(seqlen):
            next_state = torch.empty_like(state)

            for vh in range(num_v_heads):
                kh = vh // group
                decay = g[bi, t, vh]
                if channelwise_g:
                    kv_mem = (state[vh] * k[bi, t, kh].unsqueeze(-1) * decay.unsqueeze(-1)).sum(dim = -2)
                    v_t = v[bi, t, vh] - kv_mem
                    state_decay = decay.unsqueeze(-1)
                else:
                    kv_mem = (state[vh] * k[bi, t, kh].unsqueeze(-1)).sum(dim = -2)
                    v_t = v[bi, t, vh] - kv_mem * decay
                    state_decay = decay
                next_state[vh] = state[vh] * state_decay + \
                    k[bi, t, kh].unsqueeze(-1) * v_t.unsqueeze(-2) * beta[bi, t, vh]
                out[bi, t, vh] = ((next_state[vh] * q[bi, t, kh].unsqueeze(-1)).sum(dim = -2) * scale).bfloat16()

            state = next_state

        state_out[slot, 0].copy_(state)

    return out, state_out


def _run_cuda_gated_delta_rule(
    mixed_qkv: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    recurrent_state: torch.Tensor,
    slots: torch.Tensor | None,
    history: bool,
    num_k_heads: int,
    num_v_heads: int,
    k_head_dim: int,
    v_head_dim: int,
    recurrent_scales: torch.Tensor | None = None,
    state_format: int = FP32_STATE_FORMAT,
):
    out = torch.empty(
        (mixed_qkv.shape[0], mixed_qkv.shape[1], num_v_heads, v_head_dim),
        dtype = torch.bfloat16,
        device = mixed_qkv.device,
    )
    state = recurrent_state.clone()
    scales = recurrent_scales.clone() if recurrent_scales is not None else None
    slots_in = slots + 1 if history else None
    ext.cuda_recurrent_gated_delta_rule(
        mixed_qkv,
        g,
        beta,
        state,
        out,
        num_k_heads,
        num_v_heads,
        k_head_dim,
        v_head_dim,
        slots,
        history,
        slots_in,
        scales,
        state_format,
    )
    torch.cuda.synchronize()
    return out, state, scales


def _run_chunk_gated_delta_rule(
    mixed_qkv: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    recurrent_state: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    k_head_dim: int,
    v_head_dim: int,
):
    # The vendored kernels query the devices and Triton at import
    from exllamav3.vendor.fla import chunk_gated_delta_rule

    bsz, _, _ = mixed_qkv.shape
    k_dim = num_k_heads * k_head_dim
    v_dim = num_v_heads * v_head_dim

    q, k, v = torch.split(mixed_qkv, [k_dim, k_dim, v_dim], dim = -1)
    q = q.view(bsz, -1, num_k_heads, k_head_dim)
    k = k.view(bsz, -1, num_k_heads, k_head_dim)
    v = v.view(bsz, -1, num_v_heads, v_head_dim)

    out, final_state = chunk_gated_delta_rule(
        q,
        k,
        v,
        g = g,
        beta = beta,
        initial_state = recurrent_state[:, 0],
        output_final_state = True,
        use_qk_l2norm_in_kernel = True,
    )
    torch.cuda.synchronize()
    return out.to(torch.bfloat16), final_state


RECURRENT_SHAPES = [
    (1, 1, 1, 1, 64, 64),
    (2, 5, 2, 4, 64, 64),
    (3, 7, 2, 4, 128, 128),
    (1, 15, 16, 32, 128, 128),
    (2, 17, 16, 32, 128, 128),
    (1, 128, 4, 8, 256, 256),
    (2, 1024, 4, 8, 128, 128),
    (1, 2047, 2, 8, 128, 128),
    (1, 2049, 2, 8, 128, 128),
    (2, 5, 1, 2, 160, 32),
]


def _recurrent_param(shape, history):
    return pytest.param(history, *shape)


@pytest.mark.parametrize("state_dtype", [torch.float, torch.half], ids = ["fp32_state", "fp16_state"])
@pytest.mark.parametrize(
    "history,bsz,seqlen,num_k_heads,num_v_heads,k_head_dim,v_head_dim",
    [_recurrent_param(shape, history) for history in (False, True) for shape in RECURRENT_SHAPES],
)
@torch.inference_mode()
def test_cuda_recurrent_gated_delta_rule_matches_torch(
    device,
    state_dtype,
    history,
    bsz,
    seqlen,
    num_k_heads,
    num_v_heads,
    k_head_dim,
    v_head_dim,
):
    torch.manual_seed(1234)

    qkv_dim = 2 * num_k_heads * k_head_dim + num_v_heads * v_head_dim
    # Rows: slot s writes row 2s + 1 and (history) reads row 2s + 2, so neither overlaps another row
    num_slots = 2 * bsz + 2

    mixed_qkv = (torch.randn((bsz, seqlen, qkv_dim), dtype = torch.float, device = device) * 0.25).bfloat16()
    g = torch.randn((bsz, seqlen, num_v_heads), dtype = torch.float, device = device) * 0.5 - 1.0
    beta = torch.sigmoid(torch.randn((bsz, seqlen, num_v_heads), dtype = torch.float, device = device)).bfloat16()
    # fp16-representable initial values, so the fp32 reference and an fp16 pool start from the same state
    recurrent_state = (torch.randn(
        (num_slots, 1, num_v_heads, k_head_dim, v_head_dim),
        dtype = torch.float,
        device = device,
    ) * 0.05).half().float()
    pool_in = recurrent_state.to(state_dtype)
    state_format = FP32_STATE_FORMAT if state_dtype == torch.float else FP16_STATE_FORMAT
    slots = 2 * torch.arange(bsz, dtype = torch.int32, device = device) + 1

    ref_out, ref_state = _torch_gated_delta_rule(
        mixed_qkv,
        g,
        beta,
        recurrent_state,
        slots,
        history,
        num_k_heads,
        num_v_heads,
        k_head_dim,
        v_head_dim,
    )
    cuda_out, cuda_state, _ = _run_cuda_gated_delta_rule(
        mixed_qkv,
        g,
        beta,
        pool_in,
        slots,
        history,
        num_k_heads,
        num_v_heads,
        k_head_dim,
        v_head_dim,
        state_format = state_format,
    )

    assert cuda_state.dtype == state_dtype
    cuda_state = cuda_state.float()
    torch.testing.assert_close(cuda_out, ref_out, rtol = 5e-2, atol = 5e-2)
    torch.testing.assert_close(cuda_state, ref_state, rtol = 5e-2, atol = 5e-2)
    if state_dtype == torch.half:
        # One rounding of the final state: within fp16 precision of the fp32 scan
        torch.testing.assert_close(cuda_state[slots.long()], ref_state[slots.long()],
                                   rtol = 2e-3, atol = 1e-4)
    if history:
        # The base rows are left exactly as they were
        assert torch.equal(cuda_state[slots.long() + 1], recurrent_state[slots.long() + 1])
    else:
        assert torch.equal(cuda_state[slots.long() + 1], recurrent_state[slots.long() + 1])   # untouched neighbours


BITS = ext.GDN_SUPPORTED_STATE_BITS
PACKED_WIDTHS = (MIN_SUPPORTED_STATE_BITS, DEFAULT_STATE_FORMAT, MAX_SUPPORTED_STATE_BITS)
# Codec-error tolerances in quantized levels for output and final state.
CODEC_OUTPUT_LEVELS, CODEC_STATE_LEVELS = 4, 2
# A non-power-of-two scale whose nearest fp16 value rounds up, at an index inside a k slice.
CODEC_SCALE, CODEC_PEAK_INDEX = 0.1100170612, 7

CONVERT_GEOMETRIES = [
    pytest.param(bits, geometry, rotate_h32,
                 id = f"int{bits}_{'gdn' if rotate_h32 else 'kda'}_{geometry[1]}x{geometry[2]}_nv{geometry[0]}")
    for geometry, widths in (((16, 128, 128), BITS), ((4, 128, 64), (DEFAULT_STATE_FORMAT,)))
    for bits in widths
    for rotate_h32 in (False, True)
]


def _assert_convert_round_trip(packed_ref, scales_ref, decoded_ref, state_format, rotate_h32):
    decoded = torch.empty(decoded_ref.shape, dtype = decoded_ref.dtype, device = decoded_ref.device)
    ext.gdn_state_convert(
        packed_ref.clone(), scales_ref.clone(), decoded,
        state_format = state_format, rotate_h32 = rotate_h32, encode = False,
    )
    torch.testing.assert_close(decoded, decoded_ref, rtol = 2e-5, atol = 1e-7)
    repacked, rescales = torch.zeros_like(packed_ref), torch.zeros_like(scales_ref)
    ext.gdn_state_convert(
        repacked, rescales, decoded.clone(),
        state_format = state_format, rotate_h32 = rotate_h32, encode = True,
    )
    assert torch.equal(repacked, packed_ref) and torch.equal(rescales, scales_ref)


@pytest.mark.parametrize("bits,geometry,rotate_h32", CONVERT_GEOMETRIES)
@torch.inference_mode()
def test_gdn_state_convert_matches_reference(device, bits, geometry, rotate_h32):
    nv, dk, dv = geometry
    torch.manual_seed(4100 + bits + 17 * nv + dk + dv)
    state = torch.randn((nv, dk, dv), device = device) * 0.05
    packed_ref, scales_ref = quantize_pool(state.unsqueeze(0).unsqueeze(0), bits, rotate_h32 = rotate_h32)
    packed_ref, scales_ref = packed_ref[0, 0], scales_ref[0, 0]
    packed, scales = torch.full_like(packed_ref, 0x5a), torch.full_like(scales_ref, -1.0)
    ext.gdn_state_convert(packed, scales, state, state_format = bits, rotate_h32 = rotate_h32, encode = True)
    torch.testing.assert_close(scales, scales_ref, rtol = 1e-3, atol = 1e-5)
    decoded_ref = dequantize_pool(packed_ref[None, None], scales_ref[None, None], bits, rotate_h32 = rotate_h32)[0, 0]
    decoded = torch.empty_like(state)
    ext.gdn_state_convert(packed, scales, decoded, state_format = bits, rotate_h32 = rotate_h32, encode = False)
    slice_scale = scales_ref.float().index_select(1, torch.arange(dk, device = device) // ext.GDN_K_SLICE_SIZE)
    assert ((decoded - decoded_ref).abs() <= 2.0 * slice_scale / ((1 << (bits - 1)) - 1) + 1e-7).all()
    _assert_convert_round_trip(packed_ref, scales_ref, decoded_ref, bits, rotate_h32)


@pytest.mark.parametrize("bits", [pytest.param(b, id = f"int{b}") for b in PACKED_WIDTHS])
@torch.inference_mode()
def test_gdn_state_convert_edge_values(device, bits):
    nv, dk, dv = 4, 128, 64
    states = []
    for value in (0.0, CODEC_SCALE, -CODEC_SCALE, 1.5, -1.5):
        state = torch.zeros((nv, dk, dv), device = device)
        state[0, CODEC_PEAK_INDEX, 0] = value
        states.append((f"scalar_{value}", state))
    # Slice 1 has two opposite-sign peaks of equal magnitude, so strict > keeps index 3. The rest is zero.
    tie_state = torch.zeros((nv, dk, dv), device = device)
    for index, value in ((3, CODEC_SCALE), (11, -CODEC_SCALE)):
        tie_state[0, ext.GDN_K_SLICE_SIZE + index, 0] = value
    states.append(("tie_slice", tie_state))
    for rotate_h32 in (False, True):
        for label, state in states:
            packed_ref, scales_ref = quantize_pool(state.unsqueeze(0).unsqueeze(0), bits, rotate_h32 = rotate_h32)
            packed, scales = torch.full_like(packed_ref[0, 0], 0x33), torch.full_like(scales_ref[0, 0], -1.0)
            ext.gdn_state_convert(packed, scales, state, state_format = bits, rotate_h32 = rotate_h32, encode = True)
            assert torch.equal(packed, packed_ref[0, 0]), (rotate_h32, label)
            assert torch.equal(scales, scales_ref[0, 0]), (rotate_h32, label)
            decoded_ref = dequantize_pool(packed_ref, scales_ref, bits, rotate_h32 = rotate_h32)[0, 0]
            _assert_convert_round_trip(packed_ref[0, 0], scales_ref[0, 0], decoded_ref, bits, rotate_h32)


@pytest.mark.parametrize("channelwise", [False, True], ids = ["gdn_state", "kda_state"])
@pytest.mark.parametrize("bits", [pytest.param(b, id = f"int{b}") for b in PACKED_WIDTHS])
@torch.inference_mode()
def test_gdn_state_convert_matches_scan_state(device, bits, channelwise):
    nk, nv, dk, dv, seqlen = 16, (16 if channelwise else 32), 128, 128, 5
    torch.manual_seed(5200 + bits + (100 if channelwise else 0))
    mixed_qkv = (torch.randn((1, seqlen, 2 * nk * dk + nv * dv), device = device) * 0.25).bfloat16()
    g = torch.randn((1, seqlen, nv, dk) if channelwise else (1, seqlen, nv), device = device) * 0.5 - 1.0
    beta = torch.sigmoid(torch.randn((1, seqlen, nv), device = device)).bfloat16()
    rotate_h32 = not channelwise
    packed, scales = quantize_pool(torch.randn((1, 1, nv, dk, dv), device = device) * 0.05, bits,
                                   rotate_h32 = rotate_h32)
    out = torch.empty((1, seqlen, nv, dv), dtype = torch.bfloat16, device = device)
    ext.cuda_recurrent_gated_delta_rule(
        mixed_qkv, g, beta, packed, out, nk, nv, dk, dv, None, False, None, scales, bits
    )
    torch.cuda.synchronize(device)
    decoded = torch.empty((nv, dk, dv), dtype = torch.float, device = device)
    ext.gdn_state_convert(
        packed[0, 0], scales[0, 0], decoded,
        state_format = bits, rotate_h32 = rotate_h32, encode = False,
    )
    decoded_ref = dequantize_pool(packed, scales, bits, rotate_h32 = rotate_h32)[0, 0]
    torch.testing.assert_close(decoded, decoded_ref, rtol = 2e-5, atol = 1e-7)
    _assert_convert_round_trip(packed[0, 0], scales[0, 0], decoded_ref, bits, rotate_h32)


# bsz, seqlen, num_k_heads, num_v_heads, dk, dv.
PACKED_GEOMETRIES = [
    (1, 17, 16, 32, 128, 128),
    (2, 9, 16, 32, 128, 128),
    (2, 9, 4, 4, 128, 64),
    (2, 9, 1, 2, 160, 32),
]
KDA_GEOMETRY = (1, 9, 16, 16, 128, 128)

PACKED_MATRIX = [
    pytest.param(bits, geometry, history, False,
                 id = f"int{bits}_{geometry[0]}x{geometry[1]}_{geometry[4]}x{geometry[5]}_nk{geometry[2]}"
                      f"_nv{geometry[3]}{'_hist' if history else ''}")
    for bits, geometry, history in (
        [(DEFAULT_STATE_FORMAT, geometry, False) for geometry in PACKED_GEOMETRIES] +
        [(DEFAULT_STATE_FORMAT, PACKED_GEOMETRIES[0], True)] +
        [(bits, PACKED_GEOMETRIES[0], False) for bits in PACKED_WIDTHS if bits != DEFAULT_STATE_FORMAT]
    )
] + [
    pytest.param(DEFAULT_STATE_FORMAT, KDA_GEOMETRY, False, True,
                 id = f"kda_int{DEFAULT_STATE_FORMAT}_{KDA_GEOMETRY[0]}x{KDA_GEOMETRY[1]}_{KDA_GEOMETRY[4]}x"
                      f"{KDA_GEOMETRY[5]}_nk{KDA_GEOMETRY[2]}_nv{KDA_GEOMETRY[3]}")
]


@pytest.mark.parametrize("bits,geometry,history,channelwise", PACKED_MATRIX)
@torch.inference_mode()
def test_cuda_recurrent_gated_delta_rule_packed_matches_torch(device, bits, geometry, history, channelwise):
    """Packed CUDA scan vs fp32 torch scan. GDN stores H32-rotated state. KDA stores unrotated state."""
    torch.manual_seed(4321)
    bsz, seqlen, nk, nv, dk, dv = geometry
    rotate_h32 = not channelwise
    num_slots = 2 * bsz + 2
    mixed_qkv = (
        torch.randn((bsz, seqlen, 2 * nk * dk + nv * dv), dtype = torch.float, device = device) * 0.25
    ).bfloat16()
    if channelwise:
        # A distinct log decay per k channel. A headwise decay cannot reproduce this scan.
        g = (
            torch.randn((bsz, seqlen, nv, 1), device = device) * 0.2 - 1.0
            + torch.linspace(-0.4, 0.4, dk, device = device)
        )
    else:
        g = torch.randn((bsz, seqlen, nv), device = device) * 0.5 - 1.0
    beta = torch.sigmoid(torch.randn((bsz, seqlen, nv), device = device)).bfloat16()
    state, scales = quantize_pool(torch.randn((num_slots, 1, nv, dk, dv), device = device) * 0.05, bits,
                                  rotate_h32 = rotate_h32)
    assert scales.shape == (num_slots, 1, nv, dk // ext.GDN_K_SLICE_SIZE, dv)
    slots = 2 * torch.arange(bsz, dtype = torch.int32, device = device) + 1
    initial_state = dequantize_pool(state, scales, bits, rotate_h32 = False)
    ref_out, ref_state = _torch_gated_delta_rule(mixed_qkv, g, beta, initial_state, slots, history, nk, nv, dk, dv,
                                                rotate_qk = rotate_h32)
    cuda_out, cuda_state, cuda_scales = _run_cuda_gated_delta_rule(
        mixed_qkv, g, beta, state, slots, history, nk, nv, dk, dv, recurrent_scales = scales, state_format = bits,
    )
    output_state = dequantize_pool(cuda_state, cuda_scales, bits, rotate_h32 = False)
    written = slots.long()
    # Expand each slice scale to its 32 k elements to bound the per-element error.
    slice_scale = cuda_scales[written].float().squeeze(1)[
        ..., torch.arange(dk, device = device) // ext.GDN_K_SLICE_SIZE, :
    ].unsqueeze(1)
    level_error = slice_scale * (1.0 / ((1 << (bits - 1)) - 1))
    torch.testing.assert_close(cuda_out, ref_out, rtol = 0.0, atol = CODEC_OUTPUT_LEVELS * level_error.max().item())
    assert ((output_state[written] - ref_state[written]).abs() <= CODEC_STATE_LEVELS * level_error).all()
    untouched = torch.ones(num_slots, dtype = torch.bool, device = device)
    untouched[written] = False
    assert torch.equal(cuda_state[untouched], state[untouched])
    assert torch.equal(cuda_scales[untouched], scales[untouched])
    if channelwise:
        headwise_g = g.mean(dim = -1, keepdim = True).expand_as(g).contiguous()
        headwise_out, _ = _torch_gated_delta_rule(
            mixed_qkv, headwise_g, beta, initial_state, None, False, nk, nv, dk, dv
        )
        assert (headwise_out - cuda_out).abs().max().item() > 1e-3


REPLAY_SHAPES = [
    (3, 9, 2, 4, 64, 64),
    (2, 17, 4, 8, 128, 128),
    (1, 65, 2, 8, 128, 128),
    (2, 9, 2, 4, 256, 256),
    (1, 5, 16, 48, 128, 128),    # production size: a lone job is v-split and a multi-job launch is not
    (1, 5, 16, 16, 128, 128),
]
REPLAY_PARAMS = [
    pytest.param(layers, FP32_STATE_FORMAT, REC_GDN, *shape,
                 id = f"fp32_{layers}layers_{shape[0]}x{shape[1]}_{shape[4]}x{shape[5]}")
    for shapes, layer_counts in ((REPLAY_SHAPES[:1], (1, 3, 50)), (REPLAY_SHAPES[1:], (1, 3)))
    for shape in shapes
    for layers in layer_counts
] + [
    pytest.param(1, bits, kind, *shape,
                 id = f"int{bits}_{shape[0]}x{shape[1]}_{shape[4]}x{shape[5]}_{'kda' if kind == REC_KDA else 'gdn'}")
    for bits, kind, shape in (
        (DEFAULT_STATE_FORMAT, REC_GDN, REPLAY_SHAPES[4]),
        (MAX_SUPPORTED_STATE_BITS, REC_GDN, REPLAY_SHAPES[4]),
        (DEFAULT_STATE_FORMAT, REC_KDA, REPLAY_SHAPES[5]),
    )
]
REPLAY_FP16_PARAMS = [
    pytest.param(layers, FP16_STATE_FORMAT, REC_GDN, *shape,
                 id = f"fp16_{layers}layers_{shape[0]}x{shape[1]}_{shape[4]}x{shape[5]}")
    for shape, layer_counts in ((REPLAY_SHAPES[1], (3,)), (REPLAY_SHAPES[4], (1, 3)))
    for layers in layer_counts
]


LayerInputs = NamedTuple("LayerInputs", [
    ("mixed_qkv", torch.Tensor), ("g", torch.Tensor), ("beta", torch.Tensor),
    ("state", torch.Tensor), ("scales", torch.Tensor | None),
])
StatePair = NamedTuple("StatePair", [("state", torch.Tensor), ("scales", torch.Tensor | None)])


@pytest.mark.parametrize(
    "layers,state_format,kind,bsz,seqlen,num_k_heads,num_v_heads,k_head_dim,v_head_dim",
    REPLAY_PARAMS + REPLAY_FP16_PARAMS,
)
@torch.inference_mode()
def test_scan_replay_matches_kernel_prefix(
    device, layers, state_format, kind, bsz, seqlen, num_k_heads, num_v_heads, k_head_dim, v_head_dim
):
    """A speculative pass advances scratch rows from base rows; batched_scan_replay over the first p staged
    tokens of one batch row must leave the scratch row exactly as a p-token pass from the same base row does,
    for every prefix, with the jobs of several layers (own pools and inputs) in one launch. 50 layers spans
    two launches (REPLAY_MAX_JOBS)"""
    torch.manual_seed(7 + layers)
    qkv_dim = 2 * num_k_heads * k_head_dim + num_v_heads * v_head_dim
    replayed_batch_row = bsz - 1
    layer_inputs = []
    for _ in range(layers):
        mixed_qkv = (torch.randn((bsz, seqlen, qkv_dim), dtype = torch.float, device = device) * 0.25).bfloat16()
        g = torch.randn((bsz, seqlen, num_v_heads, k_head_dim) if kind == REC_KDA
                        else (bsz, seqlen, num_v_heads), dtype = torch.float, device = device) * 0.5 - 1.0
        beta = torch.sigmoid(torch.randn((bsz, seqlen, num_v_heads), dtype = torch.float, device = device)).bfloat16()
        state = torch.randn((2 * bsz, 1, num_v_heads, k_head_dim, v_head_dim), device = device) * 0.05
        if state_format == FP16_STATE_FORMAT:
            state = state.half()
        if is_packed_state_format(state_format):
            state, scales = quantize_pool(state, state_format, rotate_h32 = kind != REC_KDA)
        else:
            scales = None
        layer_inputs.append(LayerInputs(mixed_qkv, g, beta, state, scales))
    slots = 2 * torch.arange(bsz, dtype = torch.int32, device = device) + 1
    slots_in = slots - 1
    base_row, scratch_row = int(slots_in[replayed_batch_row]), int(slots[replayed_batch_row])
    untouched_rows = torch.ones(2 * bsz, dtype = torch.bool, device = device)
    untouched_rows[scratch_row] = False

    for prefix in sorted({1, 2, seqlen // 2, seqlen - 1, seqlen}):
        expected_states = []
        for layer in layer_inputs:
            expected = StatePair(layer.state.clone(), None if layer.scales is None else layer.scales.clone())
            kernel_out = torch.empty((bsz, prefix, num_v_heads, v_head_dim), dtype = torch.bfloat16, device = device)
            ext.cuda_recurrent_gated_delta_rule(
                layer.mixed_qkv[:, :prefix].contiguous(), layer.g[:, :prefix].contiguous(),
                layer.beta[:, :prefix].contiguous(), expected.state, kernel_out, num_k_heads, num_v_heads,
                k_head_dim, v_head_dim, slots, True, slots_in, expected.scales, state_format,
            )
            expected_states.append(expected)

        jobs = []
        replayed_states = []
        for layer in layer_inputs:
            replayed = StatePair(layer.state.clone(), None if layer.scales is None else layer.scales.clone())
            replayed_states.append(replayed)
            row_bytes = replayed.state.stride(0) * replayed.state.element_size()
            scale_ptr = replayed.scales.data_ptr() if replayed.scales is not None else 0
            scale_row_bytes = (replayed.scales.stride(0) * replayed.scales.element_size()
                               if replayed.scales is not None else 0)
            jobs.append(ext.ScanReplayJob(
                layer.mixed_qkv[replayed_batch_row].data_ptr(), layer.g[replayed_batch_row].data_ptr(),
                layer.beta[replayed_batch_row].data_ptr(), replayed.state.data_ptr() + base_row * row_bytes,
                replayed.state.data_ptr() + scratch_row * row_bytes, 0, prefix, 1,
                scale_ptr + base_row * scale_row_bytes, scale_ptr + scratch_row * scale_row_bytes,
            ))
        ext.batched_scan_replay(jobs, torch.device(device).index, kind, num_k_heads, num_v_heads,
                                k_head_dim, v_head_dim, state_format)
        torch.cuda.synchronize(device)
        for actual, expected, original in zip(replayed_states, expected_states, layer_inputs):
            assert torch.equal(actual.state[scratch_row], expected.state[scratch_row]), \
                f"prefix {prefix}: state differs"
            assert torch.equal(actual.state[untouched_rows], original.state[untouched_rows])
            if actual.scales is not None:
                assert torch.equal(actual.scales[scratch_row], expected.scales[scratch_row]), \
                    f"prefix {prefix}: scales differ"
                assert torch.equal(actual.scales[untouched_rows], original.scales[untouched_rows])


@pytest.mark.parametrize(
    "bsz,seqlen,num_k_heads,num_v_heads,k_head_dim,v_head_dim",
    [
        (1, 64, 1, 1, 64, 64),
        (2, 65, 2, 4, 64, 64),
        (3, 127, 2, 4, 128, 128),
    ],
)
@torch.inference_mode()
def test_chunk_gated_delta_rule_matches_torch(
    device,
    bsz,
    seqlen,
    num_k_heads,
    num_v_heads,
    k_head_dim,
    v_head_dim,
):
    torch.manual_seed(5678)

    qkv_dim = 2 * num_k_heads * k_head_dim + num_v_heads * v_head_dim
    mixed_qkv = (torch.randn((bsz, seqlen, qkv_dim), dtype = torch.float, device = device) * 0.25).bfloat16()
    g = torch.randn((bsz, seqlen, num_v_heads), dtype = torch.float, device = device) * 0.5 - 1.0
    beta = torch.sigmoid(torch.randn((bsz, seqlen, num_v_heads), dtype = torch.float, device = device)).bfloat16()
    recurrent_state = torch.randn(
        (bsz, 1, num_v_heads, k_head_dim, v_head_dim),
        dtype = torch.float,
        device = device,
    ) * 0.05

    ref_out, ref_state = _torch_gated_delta_rule(
        mixed_qkv,
        g,
        beta,
        recurrent_state,
        None,
        False,
        num_k_heads,
        num_v_heads,
        k_head_dim,
        v_head_dim,
    )
    chunk_out, chunk_state = _run_chunk_gated_delta_rule(
        mixed_qkv,
        g,
        beta,
        recurrent_state,
        num_k_heads,
        num_v_heads,
        k_head_dim,
        v_head_dim,
    )
    cuda_out, cuda_state, _ = _run_cuda_gated_delta_rule(
        mixed_qkv,
        g,
        beta,
        recurrent_state,
        None,
        False,
        num_k_heads,
        num_v_heads,
        k_head_dim,
        v_head_dim,
    )

    torch.testing.assert_close(chunk_out, ref_out, rtol = 5e-2, atol = 5e-2)
    torch.testing.assert_close(chunk_state, ref_state[:, 0], rtol = 5e-2, atol = 5e-2)
    torch.testing.assert_close(chunk_out, cuda_out, rtol = 5e-2, atol = 5e-2)
    torch.testing.assert_close(chunk_state, cuda_state[:, 0], rtol = 5e-2, atol = 5e-2)


@pytest.mark.parametrize("channelwise", [False, True], ids = ["gdn_state", "kda_state"])
@torch.inference_mode()
def test_chunk_gated_delta_rule_packed_state(device, channelwise):
    bits = MAX_SUPPORTED_STATE_BITS
    nk, nv, dk, dv = 16, (16 if channelwise else 32), 128, 128
    rotate_h32 = not channelwise
    torch.manual_seed(5679)
    mixed_qkv = (torch.randn((1, 65, 2 * nk * dk + nv * dv), device = device) * 0.25).bfloat16()
    g = torch.randn((1, 65, nv, dk) if channelwise else (1, 65, nv), device = device) * 0.5 - 1.0
    beta = torch.sigmoid(torch.randn((1, 65, nv), device = device)).bfloat16()
    state, scales = quantize_pool(
        torch.randn((1, 1, nv, dk, dv), device = device) * 0.05, bits, rotate_h32 = rotate_h32
    )
    ref_out, ref_state = _torch_gated_delta_rule(
        mixed_qkv, g, beta, dequantize_pool(state, scales, bits, rotate_h32 = rotate_h32), None, False,
        nk, nv, dk, dv, rotate_qk = False,
    )
    scan_state = RecurrentState(state_format = bits, state = state, scales = scales)
    out = gated_delta_rule_fn(
        mixed_qkv, beta, g, scan_state, None, False, True, nk, nv, nk * dk, nv * dv, dk, dv, channelwise_g = channelwise,
    )
    torch.testing.assert_close(out, ref_out, rtol = 5e-2, atol = 5e-2)
    torch.testing.assert_close(dequantize_pool(state, scales, bits, rotate_h32 = rotate_h32), ref_state,
                               rtol = 1e-2, atol = 1e-2)
    torch.testing.assert_close(scales, quantize_pool(ref_state, bits, rotate_h32 = rotate_h32)[1],
                               rtol = 1e-2, atol = 1e-3)


@pytest.mark.parametrize(
    "bsz,seqlen,num_k_heads,num_v_heads,k_head_dim,v_head_dim",
    [
        (2, 9, 2, 4, 64, 64),
        (2, 9, 4, 8, 128, 128),
        (1, 9, 2, 4, 256, 256),      # wide
    ],
)
@torch.inference_mode()
def test_cuda_recurrent_gated_delta_rule_is_bit_reproducible(device, bsz, seqlen, num_k_heads, num_v_heads, k_head_dim, v_head_dim):
    # Per-k-slice partial dot products are reduced in a fixed order.
    torch.manual_seed(99)
    qkv_dim = 2 * num_k_heads * k_head_dim + num_v_heads * v_head_dim
    mixed_qkv = (torch.randn((bsz, seqlen, qkv_dim), dtype = torch.float, device = device) * 0.25).bfloat16()
    g = torch.randn((bsz, seqlen, num_v_heads), dtype = torch.float, device = device) * 0.5 - 1.0
    beta = torch.sigmoid(torch.randn((bsz, seqlen, num_v_heads), dtype = torch.float, device = device)).bfloat16()
    recurrent_state = torch.randn((bsz + 1, 1, num_v_heads, k_head_dim, v_head_dim), dtype = torch.float, device = device) * 0.05
    slots = torch.arange(bsz, dtype = torch.int32, device = device) + 1
    runs = [_run_cuda_gated_delta_rule(mixed_qkv, g, beta, recurrent_state, slots, False,
                                       num_k_heads, num_v_heads, k_head_dim, v_head_dim) for _ in range(4)]
    for out, state, _ in runs[1:]:
        assert torch.equal(out, runs[0][0]) and torch.equal(state, runs[0][1])


# Zero-size inputs: an empty batch, sequence or v-head axis (or v_head_dim = 0) takes no step: the state (all
# slots and history entries) and the empty output are untouched. num_k_heads sets the GQA ratio and must be
# positive; k_head_dim = 0 would l2-normalize empty q / k vectors and is rejected with the other k_head_dim rules

INVALID_FORMAT_ERROR = re.escape("state_format must be fp32 (0), fp16 (1), or a packed width")
K_HEAD_DIM_ERROR = re.escape("k_head_dim must be a positive multiple of 32")
HEAD_DIMS_ERROR = re.escape("head dims must be <= 256")
MISSING_SCALES_ERROR = re.escape("packed recurrent state requires recurrent_scales")
STATE_DTYPE_ERROR = re.escape(f"recurrent_state dtype must match state_format {DEFAULT_STATE_FORMAT}")
PACKED_STATE_SHAPE_ERROR = re.escape("packed recurrent_state must be [num_rows, 1, num_v_heads, dk / 32, bits, "
                                     "v_head_dim, 4]")
PACKED_SCALES_SHAPE_ERROR = re.escape("recurrent_scales must be [num_rows, 1, num_v_heads, dk / 32, v_head_dim]")
MAMBA2_ERROR = re.escape("packed recurrent state requires a non-Mamba2 layer")

EMPTY_RULE_CASES = [
    # bsz, seqlen, nk, nv, dk, dv, history, slots, channelwise, error
    (0, 1, 2, 4, 32, 32, False, False, False, None),
    (0, 3, 2, 4, 32, 32, True, True, False, None),
    (2, 0, 2, 4, 32, 32, False, False, False, None),
    (2, 0, 2, 4, 32, 32, True, True, False, None),
    (1, 0, 2, 4, 128, 128, False, True, False, None),
    (1, 0, 1, 2, 128, 128, True, True, True, None),            # channelwise (KDA) decay
    (2, 1, 2, 0, 32, 32, False, False, False, None),
    (2, 1, 2, 4, 32, 0, False, False, False, None),
    (2, 1, 0, 0, 32, 32, False, False, False, "num_k_heads must be positive"),
    (2, 1, 2, 3, 32, 32, False, False, False, "num_v_heads must be divisible by num_k_heads"),
    (2, 1, 2, 4, 0, 32, False, False, False, K_HEAD_DIM_ERROR),
    (2, 1, 2, 4, 32, 288, False, False, False, HEAD_DIMS_ERROR),
    (2, 0, 2, 4, 160, 32, False, False, False, None),
]


@pytest.mark.parametrize("bsz, seqlen, nk, nv, dk, dv, history, use_slots, channelwise, error", EMPTY_RULE_CASES)
@torch.inference_mode()
def test_empty(device, bsz, seqlen, nk, nv, dk, dv, history, use_slots, channelwise, error):
    mixed_qkv = torch.randn(bsz, seqlen, 2 * nk * dk + nv * dv, device = device).bfloat16()
    g = -torch.rand((bsz, seqlen, nv, dk) if channelwise else (bsz, seqlen, nv), device = device)
    beta = torch.rand(bsz, seqlen, nv, device = device).bfloat16()
    state = torch.randn(2 * max(bsz, 1) + 1, 1, nv, dk, dv, device = device)
    state0 = state.clone()
    out = torch.full((bsz, seqlen, nv, dv), 777.0, dtype = torch.bfloat16, device = device)
    slots = torch.arange(bsz, dtype = torch.int32, device = device) if use_slots else None
    slots_in = slots + 1 if (use_slots and history) else None
    call = lambda: ext.cuda_recurrent_gated_delta_rule(mixed_qkv, g, beta, state, out, nk, nv, dk, dv, slots, history, slots_in)
    if error:
        with pytest.raises(RuntimeError, match = error):
            call()
    else:
        call()
    torch.cuda.synchronize(device)
    assert torch.equal(state, state0), "state modified"
    assert (torch.ones(4, device = device) + 1).sum().item() == 8.0, "a later torch op failed after the empty call"


@pytest.mark.parametrize("which", ["mixed_qkv", "g", "beta", "state", "out"])
@torch.inference_mode()
def test_rejects_non_contiguous(device, which):
    """The kernel indexes every tensor densely: a strided view (here the token-major view of a channel-major
    buffer, as the conv emits it) would be misread rather than rejected"""
    bsz, seqlen, nk, nv, dk, dv = 1, 3, 2, 4, 32, 32
    t = dict(
        mixed_qkv = torch.randn(bsz, seqlen, 2 * nk * dk + nv * dv, device = device).bfloat16(),
        g = -torch.rand(bsz, seqlen, nv, device = device),
        beta = torch.rand(bsz, seqlen, nv, device = device).bfloat16(),
        state = torch.zeros(bsz, 1, nv, dk, dv, device = device),
        out = torch.empty(bsz, seqlen, nv, dv, dtype = torch.bfloat16, device = device),
    )
    x = t[which]
    t[which] = x.transpose(-1, -2).contiguous().transpose(-1, -2)
    assert not t[which].is_contiguous()
    with pytest.raises(RuntimeError, match = "must be contiguous"):
        ext.cuda_recurrent_gated_delta_rule(t["mixed_qkv"], t["g"], t["beta"], t["state"], t["out"], nk, nv, dk, dv,
                                            None, False)


GPU_REJECT_CASES = [
    pytest.param("rule", MIN_SUPPORTED_STATE_BITS - 1, 128, 128, False, torch.int8,
                 INVALID_FORMAT_ERROR, id = "width_below"),
    pytest.param("rule", MAX_SUPPORTED_STATE_BITS + 1, 128, 128, False, torch.int8,
                 INVALID_FORMAT_ERROR, id = "width_above"),
    pytest.param("rule", DEFAULT_STATE_FORMAT, 48, 48, False, torch.int8,
                 K_HEAD_DIM_ERROR, id = "dk_not_32_divisible"),
    pytest.param("rule", DEFAULT_STATE_FORMAT, 288, 32, False, torch.int8,
                 HEAD_DIMS_ERROR, id = "dk_out_of_envelope"),
    pytest.param("rule", DEFAULT_STATE_FORMAT, 128, 257, False, torch.int8,
                 HEAD_DIMS_ERROR, id = "dv_out_of_envelope"),
    pytest.param("rule", DEFAULT_STATE_FORMAT, 96, 96, True, torch.int8,
                 MISSING_SCALES_ERROR, id = "missing_scales"),
    pytest.param("rule", DEFAULT_STATE_FORMAT, 128, 128, False, torch.int16,
                 STATE_DTYPE_ERROR, id = "wrong_dtype"),
    pytest.param("flat_state", DEFAULT_STATE_FORMAT, 128, 128, False, torch.int8,
                 PACKED_STATE_SHAPE_ERROR, id = "flat_state_shape"),
    pytest.param("flat_scales", DEFAULT_STATE_FORMAT, 128, 128, False, torch.int8,
                 PACKED_SCALES_SHAPE_ERROR, id = "flat_scales_shape"),
    pytest.param("mamba2_replay", DEFAULT_STATE_FORMAT, 128, 128, False, torch.int8,
                 MAMBA2_ERROR, id = "mamba2_replay"),
]


@pytest.mark.parametrize("kind,state_format,dk,dv,missing_scales,state_dtype,error", GPU_REJECT_CASES)
@torch.inference_mode()
def test_packed_state_gpu_rejections(device, kind, state_format, dk, dv, missing_scales, state_dtype, error):
    nk, nv = 2, 4
    slices = dk // ext.GDN_K_SLICE_SIZE
    bsz, seqlen = 1, 3
    mixed_qkv = torch.randn((bsz, seqlen, 2 * nk * dk + nv * dv), device = device).bfloat16()
    out = torch.empty((bsz, seqlen, nv, dv), dtype = torch.bfloat16, device = device)
    g = -torch.rand((bsz, seqlen, nv), device = device)
    beta = torch.rand((bsz, seqlen, nv), device = device).bfloat16()

    if kind == "flat_state":
        state = torch.zeros((2, 1, nv, dv, dk * state_format // 8), dtype = torch.int8, device = device)
        scales = torch.zeros((2, 1, nv, slices, dv), dtype = torch.half, device = device)
    elif kind == "flat_scales":
        state = torch.zeros((2, 1, nv, slices, state_format, dv, WORD_BYTES), dtype = state_dtype, device = device)
        scales = torch.zeros((2, 1, nv, dv, slices), dtype = torch.half, device = device)
    else:
        state = torch.zeros((2, 1, nv, slices, state_format, dv, WORD_BYTES), dtype = state_dtype, device = device)
        scales = None if missing_scales else torch.zeros((2, 1, nv, slices, dv), dtype = torch.half, device = device)

    if kind == "mamba2_replay":
        job = ext.ScanReplayJob(
            g.data_ptr(), g.data_ptr(), beta.data_ptr(), state.data_ptr(), state[1].data_ptr(), g.data_ptr(),
            1, 1, scales.data_ptr(), scales[1].data_ptr(),
        )
        call = lambda: ext.batched_scan_replay([job], device.index, 1, nk, nv, dk, dv, state_format)
    else:
        call = lambda: ext.cuda_recurrent_gated_delta_rule(
            mixed_qkv, g, beta, state, out, nk, nv, dk, dv, None, False, None, scales, state_format
        )
    with pytest.raises(RuntimeError, match = error):
        call()


@torch.inference_mode()
def test_scan_replay_rejects_invalid_kind(device):
    job = ext.ScanReplayJob(0, 0, 0, 0, 0, 0, 1)
    with pytest.raises(RuntimeError, match = re.escape("unsupported recurrence kind 3")):
        ext.batched_scan_replay([job], torch.device(device).index, 3, 2, 4, 64, 64, FP32_STATE_FORMAT)
