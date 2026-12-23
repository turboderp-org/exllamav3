"""
Tree-masked paged decode (PR 3): each query node attends to the prefix
(cache_seqlens positions) plus only its ancestor tree nodes, at its own
depth. Reference computed in fp32 per node: query position = past + depth,
keys < past always visible, tree keys visible iff the ancestor bit is set.
"""
import pytest
import torch

from exllamav3.modules.attention_fn.bc_attn import decode_slot_ok
from exllamav3.modules.attention_fn.triton_paged import paged_attn_triton_decode
from testlib.attention import gather_pages, rand_paged_cache
from testlib.compare import assert_rel_close


@pytest.mark.nogpu
@pytest.mark.parametrize("bsz,q_len,ok", [
    (1, 32, True), (1, 17, True), (1, 16, True),
    (4, 32, True), (8, 16, True), (8, 17, False), (1, 33, False),
])
def test_decode_slot_ok_q_len_32(bsz, q_len, ok):
    assert decode_slot_ok(bsz, q_len) == ok


def _tree(parents):
    """parents[i] = parent node index or -1 for root children. Returns
    (masks, pos_offsets) with masks[i] bit j set iff j is an ancestor of i
    (incl. i) and pos_offsets[i] = depth - 1 (root children offset 0)."""
    masks, pos_offsets = [], []
    for i, p in enumerate(parents):
        masks.append(masks[p] | (1 << i) if p >= 0 else (1 << i))
        pos_offsets.append(pos_offsets[p] + 1 if p >= 0 else 0)
    return masks, pos_offsets


def _ref_tree(q, k_prefix, v_prefix, k_tree, v_tree, masks, pos_offsets, past):
    """fp32 reference. q/k/v_tree are (B, q_len, H, D) / (B, q_len, KVH, D);
    k_prefix/v_prefix are (B, past, KVH, D) logical prefix caches."""
    B, Q, H, D = q.shape
    KVH = k_prefix.shape[2]
    g = H // KVH
    k_all = torch.cat([k_prefix, k_tree], dim=1).repeat_interleave(g, dim=2).float()
    v_all = torch.cat([v_prefix, v_tree], dim=1).repeat_interleave(g, dim=2).float()
    s = torch.einsum("bqhd,bkhd->bhqk", q.float(), k_all) * D ** -0.5
    T = past + Q
    kpos = torch.arange(T, device=q.device).view(1, T)
    mask = torch.zeros((Q, T), dtype=torch.bool, device=q.device)
    mask[:, :past] = True
    for i in range(Q):
        for j in range(Q):
            if (masks[i] >> j) & 1:
                mask[i, past + j] = True
    s = s.masked_fill(~mask.view(1, 1, Q, T), float("-inf"))
    return torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s, -1), v_all)


@pytest.mark.parametrize("parents", [
    [-1, 0, 1, 1, 2],                   # chain-ish, q_len 5
    [-1, -1, 0, 1, 0, 2, 3, 5],         # branched, q_len 8
])
def test_tree_mask_matches_reference(device, parents):
    torch.manual_seed(7)
    B, KVH, H, D, past = 1, 4, 8, 64, 40
    Q = len(parents)
    kc, vc, bt, sl = rand_paged_cache(B, past + Q + 8, KVH, D, past, device)
    k_tree = torch.randn((B, Q, KVH, D), dtype=torch.half, device=device)
    v_tree = torch.randn_like(k_tree)
    q = torch.randn((B, Q, H, D), dtype=torch.half, device=device)
    masks, pos_offsets = _tree(parents)
    tree_mask = torch.tensor([masks], dtype=torch.int32, device=device)
    pos_offsets = torch.tensor([pos_offsets], dtype=torch.int32, device=device)
    out = paged_attn_triton_decode(q, k_tree, v_tree, kc, vc, bt, sl, causal=True,
                                   tree_mask=tree_mask, pos_offsets=pos_offsets)
    ref = _ref_tree(q, gather_pages(kc, bt, past), gather_pages(vc, bt, past),
                    k_tree, v_tree, masks, pos_offsets, past)
    assert_rel_close(out, ref, 8e-3)


def test_tree_mask_chain_matches_causal(device):
    # A pure chain with pos_offsets 1..Q is causal attention over past+Q.
    torch.manual_seed(11)
    B, KVH, H, D, past, Q = 1, 4, 8, 64, 40, 32
    kc, vc, bt, sl = rand_paged_cache(B, past + Q + 8, KVH, D, past, device)
    k_tree = torch.randn((B, Q, KVH, D), dtype=torch.half, device=device)
    v_tree = torch.randn_like(k_tree)
    q = torch.randn((B, Q, H, D), dtype=torch.half, device=device)
    masks = [(1 << (i + 1)) - 1 for i in range(Q)]
    # Masks are uint32 bitmasks reinterpreted as int32 (node 31's mask is
    # 2**32 - 1, which overflows a signed int32 literal).
    import numpy as np
    tree_mask_t = torch.from_numpy(
        np.array(masks, dtype=np.uint32).view(np.int32)).unsqueeze(0).to(device)
    out = paged_attn_triton_decode(
        q, k_tree, v_tree, kc, vc, bt, sl, causal=True,
        tree_mask=tree_mask_t,
        pos_offsets=torch.arange(Q, dtype=torch.int32, device=device).unsqueeze(0))
    # Reference: causal over the full logical sequence.
    k_all = torch.cat([gather_pages(kc, bt, past), k_tree], dim=1)
    v_all = torch.cat([gather_pages(vc, bt, past), v_tree], dim=1)
    kk = k_all.repeat_interleave(H // KVH, dim=2).float()
    vv = v_all.repeat_interleave(H // KVH, dim=2).float()
    s = torch.einsum("bqhd,bkhd->bhqk", q.float(), kk) * D ** -0.5
    qpos = (past + torch.arange(Q, device=device)).view(Q, 1)
    kpos = torch.arange(past + Q, device=device).view(1, -1)
    s = s.masked_fill((kpos > qpos).view(1, 1, Q, -1), float("-inf"))
    ref = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s, -1), vv)
    assert_rel_close(out, ref, 8e-3)
