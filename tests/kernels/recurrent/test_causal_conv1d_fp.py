"""
fp16-state form of the conv update kernel (ext.cuda_causal_conv1d_update with an fp16 conv_state): fp16 or fp32
activations in token-major layout against fp32 taps, optional per-token tap offsets shared within channel
groups (dyn), and several convolutions sharing one state buffer through a channel offset. This is what
modules/short_conv.CausalConv runs; the bf16 form of the same kernel is covered by
test_causal_conv1d_update_cuda.py.

Reference: a plain causal convolution over the whole sequence from a zero history, in fp32. A sequence fed in
chunks through the state must give the same result, the rewind after a speculative pass must settle on any of
the pass's positions, and token-by-token speculative steps must record what one pass would.

A settled step of 64 tokens or more into a separate output splits the sequence into runs of tokens, one block
each (prefill chunks): it must give what the same tokens give in short steps, and leave the same state.

ext.causal_conv1d_into_stack folds a settled step's result into a residual stack in the same pass (added to
slot 0, or slot 0 pushed to another slot and restarted from the result): the same bits as the step followed by
the stack update.
"""
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext

K = 4


def make(device, bsz, seq, dim, groups, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((bsz, seq, dim), generator = g).to(device, dtype)
    w = (torch.randn((dim, K), generator = g) * 0.5).to(device)
    dyn = (torch.randn((bsz, seq, groups, K), generator = g) * 0.5).to(device) if groups else None
    return x, w, dyn


def reference(x, w, dyn):
    """w (dim, K) in conv1d order (the last tap on the current token); dyn[..., j] on the input j steps back"""
    bsz, seq, dim = x.shape
    xp = torch.nn.functional.pad(x.float(), (0, 0, K - 1, 0))
    y = torch.zeros((bsz, seq, dim), dtype = torch.float, device = x.device)
    for k in range(K):
        taps = w[:, k].view(1, 1, dim)
        if dyn is not None:
            taps = taps + dyn[..., K - 1 - k].repeat_interleave(dim // dyn.shape[2], dim = 2)
        y += xp[:, k : k + seq] * taps
    return y


def run(x, state, slots, w, dyn, history = False, incremental = False, offset = 0, out_dtype = None):
    out = torch.empty_like(x, dtype = out_dtype or x.dtype)
    ext.cuda_causal_conv1d_update(x.contiguous(), state, slots, w, None, out, False, history, incremental,
                                  dyn = dyn.contiguous() if dyn is not None else None, token_major = True,
                                  state_offset = offset)
    return out


def close(a, b, exact = False):
    # The state holds past inputs in fp16 whatever the activation type, so only an fp32 pass that never reads
    # the state back is exact
    tol = 1e-5 if exact else 4e-3
    assert (a.float() - b).abs().max().item() <= tol * b.abs().max().item()


@pytest.mark.parametrize("dtype, groups", [(torch.half, 0), (torch.float, 0), (torch.half, 8)])
@pytest.mark.parametrize("cuts", [[40], [1] * 12, [5, 1, 9, 2, 23]])
def test_chunked_matches_whole_sequence(device, dtype, groups, cuts):
    bsz, dim = 2, 520
    x, w, dyn = make(device, bsz, sum(cuts), dim, groups, dtype, 1)
    ref = reference(x, w, dyn)
    # rows of the batch in slots 3 and 1 of a state shared with another convolution's 24 leading channels
    state = torch.zeros((5, 24 + dim, K), dtype = torch.half, device = device)
    state[:, :24] = 7.0
    slots = torch.tensor([3, 1], dtype = torch.int32, device = device)
    out, a = [], 0
    for n in cuts:
        out.append(run(x[:, a : a + n], state, slots, w, dyn[:, a : a + n] if dyn is not None else None, offset = 24))
        a += n
    close(torch.cat(out, dim = 1), ref, exact = dtype == torch.float and len(cuts) == 1)
    # settled window: the last K inputs; nothing outside this convolution's channels or slots was touched
    assert torch.equal(state[3, 24:, :], x[0, -K:].half().T)
    assert torch.equal(state[1, 24:, :], x[1, -K:].half().T)
    assert bool((state[:, :24] == 7.0).all()) and bool((state[[0, 2, 4], 24:] == 0).all())


@pytest.mark.parametrize("dtype, groups", [(torch.half, 0), (torch.float, 0), (torch.half, 8)])
@pytest.mark.parametrize("keep", [0, 1, 3, 6])
def test_speculative_pass_and_rewind(device, dtype, groups, keep):
    """A history pass over 6 tokens after 9 settled ones, then a rewind that keeps `keep` of them: the next
    tokens must continue as if only those had been fed"""
    bsz, dim, pre, spec, post, hist = 1, 304, 9, 6, 5, 8
    x, w, dyn = make(device, bsz, pre + spec + post, dim, groups, dtype, 2)
    state = torch.zeros((2, dim, K + hist), dtype = torch.half, device = device)
    slots = torch.tensor([1], dtype = torch.int32, device = device)
    sl = lambda t, a, b: t[:, a : b] if t is not None else None
    run(x[:, :pre], state, slots, w, sl(dyn, 0, pre))
    o_spec = run(x[:, pre : pre + spec], state, slots, w, sl(dyn, pre, pre + spec), history = True)

    # token by token, the same pass records the same rows and gives the same outputs
    state2 = torch.zeros_like(state)
    run(x[:, :pre], state2, slots, w, sl(dyn, 0, pre))
    o_inc = [run(x[:, pre + t : pre + t + 1], state2, slots, w, sl(dyn, pre + t, pre + t + 1),
                 history = True, incremental = t > 0) for t in range(spec)]
    # (one pass keeps its own inputs in fp32 registers, single steps read them back from the fp16 state)
    if dtype == torch.half:
        assert torch.equal(torch.cat(o_inc, dim = 1), o_spec)
    else:
        close(torch.cat(o_inc, dim = 1), o_spec.float())
    assert torch.equal(state2[1, :, -spec:], state[1, :, -spec:])

    es = state.element_size()
    base = state.data_ptr() + 1 * state.stride(0) * es
    job = ext.ConvRewindJob(base + (state.shape[-1] - (spec - keep) - K) * es, base, dim, K, state.stride(1))
    ext.batched_conv_rewind([job], torch.device(device).index)

    # continue with fresh tokens after the kept part
    cont = torch.cat((x[:, : pre + keep], x[:, pre + spec :]), dim = 1)
    cont_dyn = torch.cat((dyn[:, : pre + keep], dyn[:, pre + spec :]), dim = 1) if dyn is not None else None
    ref = reference(cont, w, cont_dyn)
    o_post = run(x[:, pre + spec :], state, slots, w, sl(dyn, pre + spec, pre + spec + post))
    close(o_post, ref[:, pre + keep :])
    if keep:
        close(o_spec[:, :keep], ref[:, pre : pre + keep])


@pytest.mark.parametrize("dtype, groups, out_dtype", [(torch.half, 0, None), (torch.float, 0, None), (torch.half, 8, None),
                                                      (torch.half, 0, torch.float)])
@pytest.mark.parametrize("seq", [64, 65, 333, 1000])
def test_long_settled_step_matches_short_steps(device, dtype, groups, out_dtype, seq):
    bsz, dim, pre = 2, 520, 7
    x, w, dyn = make(device, bsz, pre + seq, dim, groups, dtype, 5)
    sl = lambda t, a, b: t[:, a : b] if t is not None else None
    slots = torch.tensor([3, 1], dtype = torch.int32, device = device)

    def fresh():
        state = torch.zeros((5, 24 + dim, K), dtype = torch.half, device = device)
        state[:, :24] = 7.0
        # a few tokens first, so the long step starts from a state that is not zero
        run(x[:, :pre], state, slots, w, sl(dyn, 0, pre), offset = 24)
        return state

    state = fresh()
    long = run(x[:, pre:], state, slots, w, sl(dyn, pre, pre + seq), offset = 24, out_dtype = out_dtype)

    state2 = fresh()
    short, a = [], pre
    while a < pre + seq:
        n = min(37, pre + seq - a)
        short.append(run(x[:, a : a + n], state2, slots, w, sl(dyn, a, a + n), offset = 24, out_dtype = out_dtype))
        a += n
    short = torch.cat(short, dim = 1)

    if dtype == torch.half:
        # fp16 inputs survive the state exactly: the two orders of work give the same bits
        assert torch.equal(long, short)
    else:
        close(long, short.float())
    close(long, reference(x, w, dyn)[:, pre:])
    assert torch.equal(state, state2)
    assert torch.equal(state[3, 24:, :], x[0, -K:].half().T) and torch.equal(state[1, 24:, :], x[1, -K:].half().T)
    assert bool((state[:, :24] == 7.0).all()) and bool((state[[0, 2, 4], 24:] == 0).all())


@pytest.mark.parametrize("dtype", [torch.half, torch.float])
@pytest.mark.parametrize("push", [-1, 3])
@pytest.mark.parametrize("seq", [1, 9, 200])
def test_into_stack(device, dtype, push, seq):
    bsz, dim, pre, n_slots = 2, 520, 7, 5
    x, w, _ = make(device, bsz, pre + seq, dim, 0, dtype, 8)
    slots = torch.tensor([3, 1], dtype = torch.int32, device = device)
    g = torch.Generator().manual_seed(9)
    stack = torch.randn((bsz, seq, n_slots, dim), generator = g).to(device)

    def fresh():
        state = torch.zeros((5, 24 + dim, K), dtype = torch.half, device = device)
        state[:, :24] = 7.0
        run(x[:, :pre], state, slots, w, None, offset = 24)
        return state

    state = fresh()
    y = run(x[:, pre:], state, slots, w, None, offset = 24, out_dtype = torch.float)
    want = stack.clone()
    if push >= 0:
        want[:, :, push] = want[:, :, 0]
        want[:, :, 0] = y
    else:
        want[:, :, 0] += y

    state2 = fresh()
    got = stack.clone()
    ext.causal_conv1d_into_stack(x[:, pre:].contiguous(), state2, slots, w, got, push_slot = push, state_offset = 24)
    assert torch.equal(got, want) and torch.equal(state2, state)


def test_fp32_out_from_fp16(device):
    """fp16 activations with an fp32 result: the fp16 result is this one rounded"""
    x, w, _ = make(device, 2, 9, 200, 0, torch.half, 4)
    o32 = run(x, torch.zeros((2, 200, K), dtype = torch.half, device = device), None, w, None, out_dtype = torch.float)
    o16 = run(x, torch.zeros((2, 200, K), dtype = torch.half, device = device), None, w, None)
    assert o32.dtype == torch.float and torch.equal(o32.half(), o16)
    close(o32, reference(x, w, None), exact = True)


def test_rejects_mixed_forms(device):
    x, w, dyn = make(device, 1, 4, 64, 8, torch.half, 3)
    state = torch.zeros((1, 64, K), dtype = torch.half, device = device)
    with pytest.raises(RuntimeError):
        # fp32 activations take no per-token taps
        run(x.float(), state, None, w, dyn)
    with pytest.raises(RuntimeError):
        # the fp16-state form is token-major only
        out = torch.empty_like(x)
        ext.cuda_causal_conv1d_update(x, state, None, w, None, out, False, False)
