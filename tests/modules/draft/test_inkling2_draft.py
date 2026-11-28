"""
Inkling 2 block drafter: the mapping from the checkpoint's tap ids (layer executions of the looped target) to
the layer instances that export them, the head's split recurrence against the reference's single projection,
the per-consumer tap mixes, and the two target-side pieces it relies on: an embedding norm that leaves
multimodal rows alone and a layer map that stays with the text component.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from exllamav3.architecture.inkling2_loop_mtp import read_inkling2_mtp_config
from exllamav3.model.model import Model
from exllamav3.modules import RMSNorm
from exllamav3.modules.arch_specific.inkling2_mtp import Inkling2DraftInput, Inkling2MarkovHead
from exllamav3.tokenizer.mm_embedding import FIRST_MM_EMBEDDING_INDEX

LOOP_VISITS = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))


def mtp_config(visits, **overrides):
    d = {
        "hidden_size": 64, "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "intermediate_size": 128, "rms_norm_eps": 1e-6, "rope_theta": 1e6,
        "local_layer_ids": [0, 2], "sliding_window_size": 1024, "block_size": 8, "markov_rank": 16,
        "markov_head_type": "rnn_hidden", "target_layer_ids": [5, 23, 41, len(visits)],
    }
    d.update(overrides)
    config = SimpleNamespace(
        hidden_size = 64,
        read_cfg = lambda t, key, default: d if key == "mtp_config" else default,
        stc = SimpleNamespace(has_tensor = lambda key: key == "mask_embed"),
    )
    return read_inkling2_mtp_config(config, visits)


@pytest.mark.nogpu
def test_taps_map_to_the_layer_instances_before_them():
    # Tap v is the state before execution v: the output of execution v - 1, here the fifth layer, the fifth
    # loop layer on its second pass and the eleventh on its third
    m = mtp_config(LOOP_VISITS)
    assert m.export_layers == [(4, 0), (10, 1), (16, 2)]
    plain = mtp_config(list(range(24)), target_layer_ids = [5, 12, 24])
    assert plain.export_layers == [(4, 0), (11, 0)]


@pytest.mark.nogpu
@pytest.mark.parametrize("ids", [[5, 23, 41], [23, 5, 48], [0, 48], [5, 18, 48], [48]])
def test_unsupported_taps_are_refused(ids):
    # The last tap has to be the final output; ascending; not the embedding; not the start of a repeated pass
    with pytest.raises(AssertionError):
        mtp_config(LOOP_VISITS, target_layer_ids = ids)


@pytest.mark.nogpu
def test_drafter_absent_without_its_tensors():
    config = SimpleNamespace(
        hidden_size = 64,
        read_cfg = lambda t, key, default: {"hidden_size": 64} if key == "mtp_config" else default,
        stc = SimpleNamespace(has_tensor = lambda key: False),
    )
    assert read_inkling2_mtp_config(config, LOOP_VISITS) is None


@pytest.mark.nogpu
def test_head_recurrence_matches_single_projection():
    g = torch.Generator().manual_seed(3)
    d, r, vocab, bsz, steps = 48, 8, 50, 3, 5
    w1 = torch.randn(vocab, r, generator = g)
    rnn = torch.randn(3 * r, 2 * r + 2 * d, generator = g) * 0.2
    b_rnn = torch.randn(3 * r, generator = g) * 0.2
    w_out, b_out = torch.randn(d, r, generator = g) * 0.2, torch.randn(d, generator = g) * 0.2

    head = object.__new__(Inkling2MarkovHead)
    head.rank, head.hidden_size = r, d
    head.w1, head.w_step, head.w_block, head.b_rnn = w1, rnn[:, : 2 * r].contiguous(), rnn[:, 2 * r :].contiguous(), b_rnn
    head.w_out, head.b_out = w_out, b_out

    hidden = torch.randn(bsz, steps, d, generator = g)
    taps = torch.randn(bsz, d, generator = g)
    prev = torch.randint(0, vocab, (bsz, steps), generator = g)

    terms = head.block_terms(hidden, taps)
    state = torch.zeros(bsz, r)
    ref_state = torch.zeros(bsz, r)
    for i in range(steps):
        state, correction = head.step(state, prev[:, i], terms[:, i])
        # Reference: one projection of [state, previous token, hidden, taps], then the gates
        x = torch.cat((ref_state, w1[prev[:, i]], hidden[:, i], taps), dim = -1)
        gate, cand, out = F.linear(x, rnn, b_rnn).chunk(3, dim = -1)
        gate = torch.sigmoid(gate)
        ref_state = gate * ref_state + (1 - gate) * torch.tanh(cand)
        ref_correction = F.linear(torch.tanh(out), w_out, b_out)
        torch.testing.assert_close(state, ref_state, atol = 1e-5, rtol = 1e-5)
        torch.testing.assert_close(correction, ref_correction, atol = 1e-5, rtol = 1e-5)


@pytest.mark.parametrize("d, r, bsz", [(2304, 256, 1), (300, 40, 3), (67, 9, 8)])
def test_head_step_on_device_matches_torch(device, d, r, bsz):
    """walk_step is step: the state in place, and the corrected hidden state in half precision"""
    g = torch.Generator().manual_seed(d)
    rnd = lambda *shape, scale = 1.0: (torch.randn(shape, generator = g) * scale).to(device)
    vocab, steps = 50, 4
    head = object.__new__(Inkling2MarkovHead)
    head.rank, head.hidden_size = r, d
    head.w1 = rnd(vocab, r).half()
    head.w_step = rnd(3 * r, 2 * r, scale = (2 * r) ** -0.5)
    head.w_out, head.b_out = rnd(d, r, scale = r ** -0.5), rnd(d, scale = 0.2)

    hidden = rnd(steps, bsz, d)
    terms = rnd(steps, bsz, 3 * r)
    prev = torch.randint(0, vocab, (steps, bsz), generator = g).to(device)
    state, ref_state = torch.zeros((bsz, r), device = device), torch.zeros((bsz, r), device = device)
    scratch = torch.empty((bsz, 3 * r), device = device)
    out = torch.empty((bsz, d), dtype = torch.half, device = device)
    for i in range(steps):
        head.walk_step(state, prev[i], terms[i], hidden[i], scratch, out)
        ref_state, correction = head.step(ref_state, prev[i], terms[i])
        torch.testing.assert_close(state, ref_state, atol = 1e-5, rtol = 1e-5)
        torch.testing.assert_close(out.float(), (hidden[i] + correction).half().float(), atol = 2e-3, rtol = 2e-3)


@pytest.mark.parametrize("d, k, bsz", [(2304, 2304, 1), (296, 320, 2)])
def test_head_walk_through_a_sparse_head_is_its_steps(device, d, k, bsz):
    """walk_sparse is walk_step and the sparse head's argmax, step after step, with the head's output transforms
    on the confidence"""
    from exllamav3.ext import exllamav3_ext as ext
    g = torch.Generator().manual_seed(k)
    rnd = lambda *shape, scale = 1.0: (torch.randn(shape, generator = g) * scale).to(device)
    r, vocab, steps, n_alloc, n_active = 40, 500, 5, 256, 200
    head = object.__new__(Inkling2MarkovHead)
    head.rank, head.hidden_size = r, d
    head.w1 = rnd(vocab, r).half()
    head.w_step = rnd(3 * r, 2 * r, scale = (2 * r) ** -0.5)
    head.w_out, head.b_out = rnd(d, r, scale = r ** -0.5), rnd(d, scale = 0.2)

    cols = torch.randperm(vocab, generator = g)[:n_alloc].to(device)
    args = (
        rnd(k, n_alloc, scale = k ** -0.5).half(), rnd(n_alloc), n_active, cols,
        torch.empty((16 * 4 * n_alloc,), device = device), 0.5, 3.0, 2.0,
    )
    sparse = SimpleNamespace(device = device, k = k, fused_args = lambda rows: args if rows <= 2 else None)

    hidden = rnd(steps, bsz, d)
    terms = rnd(steps, bsz, 3 * r)
    anchor = torch.randint(0, vocab, (bsz,), generator = g).to(device)
    ids, conf = head.walk_sparse(anchor, terms, hidden, sparse)
    assert torch.equal(ids[0], anchor)

    state = torch.zeros((bsz, r), device = device)
    scratch = torch.empty((bsz, 3 * r), device = device)
    prev = anchor
    for i in range(steps):
        y = torch.empty((bsz, d), dtype = torch.half, device = device)
        head.walk_step(state, prev, terms[i], hidden[i], scratch, y)
        y = F.pad(y, (0, k - d)).contiguous()
        prev = torch.empty((bsz,), dtype = torch.long, device = device)
        raw = torch.empty((bsz,), device = device)
        ext.sparse_head_argmax(y, args[0], args[1], n_active, cols, prev, raw, args[4], None, None)
        assert torch.equal(ids[i + 1], prev)
        assert (prev.unsqueeze(1) == cols[:n_active]).any(dim = 1).all()
        torch.testing.assert_close(conf[i], torch.tanh(raw * 0.5 / 3.0) * 3.0 * 2.0, rtol = 1e-5, atol = 1e-6)

    assert head.walk_sparse(anchor.repeat(2)[:3], terms[:, :1].repeat(1, 3, 1), hidden[:, :1].repeat(1, 3, 1), sparse) is None


def test_context_is_a_normalized_mix_per_consumer(device):
    g = torch.Generator().manual_seed(4)
    d, taps_n, consumers, eps = 64, 4, 3, 1e-6
    fuse = torch.randn(consumers, taps_n, generator = g)
    inp = object.__new__(Inkling2DraftInput)
    inp.device = device
    inp.alpha = torch.softmax(fuse, dim = -1).to(device)
    inp.norms = []
    weights = []
    for _ in range(consumers):
        norm = RMSNorm(config = None, key = "n", rms_norm_eps = eps, out_dtype = torch.half)
        w = (0.5 + torch.rand(d, generator = g)).half()
        norm.weight = torch.nn.Parameter(w.to(device), requires_grad = False)
        norm.device = device
        inp.norms.append(norm)
        weights.append(w.float())
    taps = torch.randn(2, 7, taps_n, d, generator = g).half()
    for c in (0, 1, -1):
        out = inp.context(taps.to(device), c).float().cpu()
        mixed = (taps.float() * torch.softmax(fuse, -1)[c].view(-1, 1)).sum(-2)
        ref = mixed * torch.rsqrt(mixed.pow(2).mean(-1, keepdim = True) + eps) * weights[c]
        torch.testing.assert_close(out, ref, atol = 2e-3, rtol = 2e-3)


def test_embedding_norm_leaves_multimodal_rows(device):
    g = torch.Generator().manual_seed(5)
    d = 64
    norm = RMSNorm(config = None, key = "n", rms_norm_eps = 1e-6, out_dtype = torch.float, skip_mm_embeddings = True)
    norm.weight = torch.nn.Parameter((0.5 + torch.rand(d, generator = g)).half().to(device), requires_grad = False)
    norm.device = device
    x = (torch.randn(1, 6, d, generator = g) * 3).to(device)
    ids = torch.tensor([[1, 2, FIRST_MM_EMBEDDING_INDEX, FIRST_MM_EMBEDDING_INDEX + 1, 3, 4]])
    plain = norm.forward(x.clone(), {})
    mixed = norm.forward(x.clone(), {"input_ids": ids, "indexed_embeddings": [object()]})
    torch.testing.assert_close(mixed[0, [0, 1, 4, 5]], plain[0, [0, 1, 4, 5]])
    torch.testing.assert_close(mixed[0, 2:4], x[0, 2:4])
    # Without multimodal embeddings in the batch nothing is looked up
    same = norm.forward(x.clone(), {"input_ids": ids})
    torch.testing.assert_close(same, plain)


@pytest.mark.nogpu
def test_layer_map_stays_with_the_text_component():
    stub = SimpleNamespace(config = SimpleNamespace(layer_map = [0, 1, 1, 2]))
    assert Model.layer_map(stub) == [0, 1, 1, 2]
    stub.component = "text"
    assert Model.layer_map(stub) == [0, 1, 1, 2]
    assert Model.get_layer_instances(SimpleNamespace(layer_map = lambda: [0, 1, 1, 2]), 1) == [(1, 0), (1, 1)]
    for component in ("vision", "mtp"):
        stub.component = component
        assert Model.layer_map(stub) is None
