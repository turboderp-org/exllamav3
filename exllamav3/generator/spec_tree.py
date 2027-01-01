"""
Best-first anchor-rooted draft tree and ZE orchestration for speculative verification (N <= 32).

Node 0 is the anchor token (depth 0, pos_offset 0, tree_mask bit 0).
Nodes 1..n_total-1 are draft tokens expanded by decreasing cumulative log-score.
`tree_mask[i]` is a uint32 bitmask with bit j set iff node j is an ancestor of
node i (including i itself), fitting in one 32-bit register for tree-masked decode.
"""

from dataclasses import dataclass, field
import heapq
import math
import numpy as np
import torch

from ..constants import PAGE_SIZE
from ..ext import exllamav3_ext as ext

__all__ = [
    "MAX_TREE_N",
    "ZE_BETA",
    "DraftTree",
    "build_draft_tree",
    "build_draft_tree_fn",
    "peek_rng_u32",
    "ze_draft_from_topk",
    "compact_tree_kv",
]

MAX_TREE_N = 32
ZE_BETA = 0.25


@dataclass
class DraftTree:
    """Anchor-rooted draft tree of at most MAX_TREE_N total nodes (node 0 = anchor)."""

    draft_tokens: list[int] = field(default_factory=list)   # nodes 1..n_total-1
    children: list[list[int]] = field(default_factory=lambda: [[]])
    pos_offsets: list[int] = field(default_factory=lambda: [0])
    tree_mask: list[int] = field(default_factory=lambda: [1])

    @property
    def n_total(self) -> int:
        return len(self.pos_offsets)

    def add_node(self, token_id: int, parent: int = 0) -> int:
        if not (0 <= parent < self.n_total):
            raise ValueError(f"invalid parent {parent} for tree with {self.n_total} nodes")
        if self.n_total >= MAX_TREE_N:
            raise ValueError(f"draft tree exceeds MAX_TREE_N={MAX_TREE_N}")
        idx = self.n_total
        self.draft_tokens.append(int(token_id))
        self.children[parent].append(idx)
        self.children.append([])
        self.pos_offsets.append(self.pos_offsets[parent] + 1)
        self.tree_mask.append(self.tree_mask[parent] | (1 << idx))
        return idx


def build_draft_tree_fn(children_fn, budget: int = 16, max_depth: int = 16) -> DraftTree:
    """Build a best-first anchor-rooted draft tree up to `budget` total nodes (anchor included).

    children_fn(depth, parent_token) -> iterable of (token_id, log_score), where depth is 0-based
    (0 = children of anchor, parent_token is None at depth 0, else parent's token_id).
    """
    if budget < 2 or budget > MAX_TREE_N:
        raise ValueError(f"budget must be in 2..{MAX_TREE_N}")
    tree = DraftTree()
    heap: list[tuple[float, int, int, int]] = []  # (-cum_score, seq, parent_idx, token_id)
    seq = 0
    seen: set[tuple[int, int]] = set()

    def push_children(parent: int, cum_score: float, parent_tok: int | None):
        nonlocal seq
        d = tree.pos_offsets[parent]
        if d >= max_depth:
            return
        for tok, score in children_fn(d, parent_tok):
            s = float(score)
            if not math.isfinite(s):
                continue
            key = (parent, int(tok))
            if key in seen:
                continue
            seen.add(key)
            heapq.heappush(heap, (-(cum_score + s), seq, parent, int(tok)))
            seq += 1

    push_children(0, 0.0, None)
    while heap and tree.n_total < budget:
        neg_score, _, parent, tok = heapq.heappop(heap)
        idx = tree.add_node(tok, parent)
        if tree.n_total < budget:
            push_children(idx, -neg_score, tok)
    return tree


def build_draft_tree(cand_ids, cand_scores, budget: int = 16, max_depth: int | None = None) -> DraftTree:
    """Unary best-first draft tree where candidates depend only on depth d."""
    depth_limit = len(cand_ids) if max_depth is None else min(max_depth, len(cand_ids))
    return build_draft_tree_fn(
        lambda d, _ptok: zip(cand_ids[d], cand_scores[d]),
        budget = budget,
        max_depth = depth_limit,
    )


def peek_rng_u32(job, count: int) -> list[int]:
    """Peek the next `count` sampler rand_u32 seeds from `job.rng` without advancing its state."""
    state = job.rng.getstate()
    try:
        return [job.rng.randint(0, (1 << 32) - 1) for _ in range(count)]
    finally:
        job.rng.setstate(state)


def _upload_tape_u32(generator, job, count: int, device: torch.device) -> torch.Tensor:
    """Peek `count` upcoming sampler seeds from `job.rng` into a reusable pinned buffer and upload."""
    pin = getattr(generator, "_ze_r_u32_pinned", None)
    if pin is None or pin.shape[0] < count:
        pin = torch.empty((max(count, 32),), dtype = torch.long, pin_memory = True)
        generator._ze_r_u32_pinned = pin
    host = pin[:count]
    for j, r in enumerate(peek_rng_u32(job, count)):
        host[j] = r
    return host.to(device, non_blocking = True)


def _pack_tree_meta(generator, tree: DraftTree) -> dict:
    """Pack DraftTree metadata into reusable pinned int32 buffers for zero-alloc H2D."""
    n = tree.n_total
    bufs = getattr(generator, "_ze_tree_meta_pinned", None)
    if bufs is None:
        bufs = (
            torch.empty((1, MAX_TREE_N), dtype = torch.int32, pin_memory = True),
            torch.empty((1, MAX_TREE_N), dtype = torch.int32, pin_memory = True),
        )
        generator._ze_tree_meta_pinned = bufs
    mask_pin, off_pin = bufs
    mask_pin[0, :n].copy_(torch.from_numpy(np.asarray(tree.tree_mask, dtype = np.uint32).view(np.int32)))
    for i, off in enumerate(tree.pos_offsets):
        off_pin[0, i] = off
    return {
        "n_total": n,
        "draft_tokens": tree.draft_tokens,
        "children": tree.children,
        "tree_mask": mask_pin[:, :n],
        "pos_offsets": off_pin[:, :n],
    }


def ze_draft_from_topk(
    generator,
    topk_res: tuple[torch.Tensor, torch.Tensor],
    active_gen_jobs: list,
    out_state: torch.Tensor,
    params: dict,
    batch_ids: torch.Tensor,
) -> tuple[torch.Tensor, dict | None]:
    """Build a ZE best-first draft tree (selector-scored or unary) or tape-reweighted linear chain.

    Returns (draft_ids_slice, active_tree_dict_or_None).
    """
    top_vals, top_ids = topk_res  # (bsz, W, K) on CUDA
    batch_size, W_eff, K_eff = top_ids.shape
    job0 = active_gen_jobs[0] if len(active_gen_jobs) == 1 else None
    can_tree = (
        job0 is not None
        and generator.spec_tree_n >= 4
        and W_eff >= 2
        and len(job0.sequences) == 1
        and getattr(job0.sampler, "inv_temp", 0.0) > 0.0
        and job0.checkpoint is None
        and job0.forced_ids is None
        and job0.new_tokens >= job0.min_new_tokens
        and not any(f.is_active or f.trigger_token is not None for f in job0.filters)
        and not job0.sampler.reqs_past_ids
    )
    if can_tree:
        inv_temp = float(job0.sampler.inv_temp)
        B_top = min(4, K_eff)
        budget = min(generator.spec_tree_n, generator.max_draft_tokens + 1, MAX_TREE_N)
        selector = getattr(generator.draft_model, "selector", None)
        use_sel = (
            selector is not None
            and hasattr(selector, "score_tree_lattice")
            and getattr(selector, "pred_codebook", None) is not None
            and getattr(selector, "succ_codebook", None) is not None
        )
        if use_sel:
            anchor_t = params.get("dflash2_anchor_ids")
            anchor_ref = anchor_t[:, -1] if anchor_t is not None else batch_ids[0, -1]
            corr_0, corr_rest = selector.score_tree_lattice(
                out_state[0, 1:W_eff + 1], top_vals[0], top_ids[0], anchor_ref
            )
            dev = corr_0.device
            ids_sel = top_ids[0].to(dev)
            r_u32 = _upload_tape_u32(generator, job0, W_eff, dev)
            log_u = torch.log(ext.curand_tape_uniforms(r_u32, ids_sel))  # (W_eff, K)
            q0 = torch.softmax(corr_0 * inv_temp, dim = -1).clamp_min(1e-12)
            s0 = torch.log_softmax((ZE_BETA / q0) * log_u[0], dim = -1)
            t0_vals, t0_idx = torch.topk(s0, B_top)
            t0_ids = ids_sel[0][t0_idx].to(torch.int32)
            t0_v32 = t0_vals.float().view(torch.int32)

            if corr_rest is not None:
                qr = torch.softmax(corr_rest * inv_temp, dim = -1).clamp_min(1e-12)
                sr = torch.log_softmax((ZE_BETA / qr) * log_u[1:].unsqueeze(1), dim = -1)
                tr_vals, tr_idx = torch.topk(sr, B_top, dim = -1)
                tr_ids = torch.gather(ids_sel[1:].unsqueeze(1).expand(-1, K_eff, -1), -1, tr_idx).to(torch.int32)
                # Pack all 5 host-bound arrays into ONE contiguous int32 GPU buffer -> 1 single D2H sync
                packed_gpu = torch.cat([
                    t0_ids.reshape(-1),
                    t0_v32.reshape(-1),
                    ids_sel[:-1].to(torch.int32).reshape(-1),
                    tr_ids.reshape(-1),
                    tr_vals.float().view(torch.int32).reshape(-1),
                ])
                packed_np = packed_gpu.cpu().numpy()
                o0 = B_top
                o1 = o0 + B_top
                n_prev = (W_eff - 1) * K_eff
                o2 = o1 + n_prev
                n_tr = n_prev * B_top
                o3 = o2 + n_tr
                top0_ids = packed_np[:o0].tolist()
                top0_vals = packed_np[o0:o1].view(np.float32).tolist()
                ids_prev = packed_np[o1:o2].reshape(W_eff - 1, K_eff).tolist()
                tr_ids_cpu = packed_np[o2:o3].reshape(W_eff - 1, K_eff, B_top).tolist()
                tr_vals_cpu = packed_np[o3:].view(np.float32).reshape(W_eff - 1, K_eff, B_top).tolist()
                prev_map = [{tok: k_i for k_i, tok in enumerate(row)} for row in ids_prev]
            else:
                packed_np = torch.cat([t0_ids.reshape(-1), t0_v32.reshape(-1)]).cpu().numpy()
                top0_ids = packed_np[:B_top].tolist()
                top0_vals = packed_np[B_top:].view(np.float32).tolist()

            def children_fn(d, ptok):
                if d == 0:
                    return zip(top0_ids, top0_vals)
                k_i = prev_map[d - 1].get(ptok)
                return () if k_i is None else zip(tr_ids_cpu[d - 1][k_i], tr_vals_cpu[d - 1][k_i])

            tree = build_draft_tree_fn(children_fn, budget = budget, max_depth = W_eff)
        else:
            r_u32 = _upload_tape_u32(generator, job0, W_eff, top_ids.device)
            u = ext.curand_tape_uniforms(r_u32, top_ids[0])
            q = torch.softmax(top_vals[0].float() * inv_temp, dim = -1).clamp_min(1e-12)
            scores = torch.log_softmax((ZE_BETA / q) * torch.log(u), dim = -1)
            s_vals, s_idx = torch.topk(scores, B_top, dim = -1)
            cand_ids = torch.gather(top_ids[0], -1, s_idx).cpu().tolist()
            cand_scores = s_vals.cpu().tolist()
            tree = build_draft_tree(cand_ids, cand_scores, budget = budget, max_depth = W_eff)

        n_draft = len(tree.draft_tokens)
        dst = generator.draft_ids_pinned[0]
        for i, tok in enumerate(tree.draft_tokens):
            dst[i] = tok
        return generator.draft_ids_pinned[:1, :n_draft], _pack_tree_meta(generator, tree)

    chosen = torch.empty((batch_size, W_eff), dtype = torch.long, device = top_ids.device)
    for b, job in enumerate(active_gen_jobs):
        inv_temp = float(getattr(job.sampler, "inv_temp", 0.0))
        if inv_temp > 0.0 and job.forced_ids is None:
            r_u32 = _upload_tape_u32(generator, job, W_eff, top_ids.device)
            u = ext.curand_tape_uniforms(r_u32, top_ids[b])
            log_q = torch.log_softmax(top_vals[b].float() * inv_temp, dim = -1)
            race = log_q - torch.log(torch.clamp(-torch.log(u), min = 1e-20))
            chosen[b] = torch.gather(top_ids[b], -1, torch.argmax(race, dim = -1, keepdim = True)).squeeze(-1)
        else:
            chosen[b] = top_ids[b, :, 0]
    generator.draft_ids_pinned[:batch_size, :W_eff].copy_(chosen)
    return generator.draft_ids_pinned[:batch_size, :W_eff], None


def compact_tree_kv(
    generator,
    job,
    batch_states,
    block_index: torch.Tensor,
    base_kv_pos: int,
    n_total: int,
    accepted_nodes: list[int],
    draft_tokens_list: list[int],
):
    """Compact non-contiguous accepted tree KV rows into contiguous positions base_kv_pos..+L-1."""
    if accepted_nodes == list(range(len(accepted_nodes))):
        return
    from ..cache import CacheLayer_fp16, CacheLayer_quant
    from ..modules.sliding_attn import SWAState

    if generator.model.loaded_tp:
        swa_slot, swa_base = None, 0
        if batch_states is not None and len(batch_states) > 0 and isinstance(batch_states[0], SWAState):
            rs = batch_states[0]
            swa_slot = rs.slot
            swa_base = (rs.position - n_total) - rs.window_beg
        generator.model.tp_cache_tree_compact(
            id(generator.cache),
            block_index[0].tolist(),
            base_kv_pos,
            accepted_nodes,
            swa_slot,
            swa_base,
        )
    else:
        src_by_dev = {}
        bt_by_dev = {}
        zero_bt_by_dev = {}

        def get_src(dev):
            t = src_by_dev.get(dev)
            if t is None:
                t = torch.tensor(accepted_nodes, dtype = torch.int32, device = dev)
                src_by_dev[dev] = t
            return t

        def get_bt(dev):
            t = bt_by_dev.get(dev)
            if t is None:
                t = block_index[0].to(device = dev, dtype = torch.int32, non_blocking = True).contiguous()
                bt_by_dev[dev] = t
            return t

        def get_zero_bt(dev):
            t = zero_bt_by_dev.get(dev)
            if t is None:
                t = torch.zeros(1, dtype = torch.int32, device = dev)
                zero_bt_by_dev[dev] = t
            return t

        for layer in generator.cache.layers.values():
            if isinstance(layer, CacheLayer_fp16) and layer.k is not None:
                dev = layer.k.device
                ext.paged_kv_compact(layer.k, layer.v, get_bt(dev), base_kv_pos, get_src(dev))
            elif isinstance(layer, CacheLayer_quant) and layer.qk is not None:
                dev = layer.qk.device
                bt = get_bt(dev)
                src = get_src(dev)
                ext.paged_kv_compact(layer.qk, layer.qv, bt, base_kv_pos, src)
                ext.paged_kv_compact(layer.sk, layer.sv, bt, base_kv_pos, src)

        if batch_states is not None and len(batch_states) > 0 and isinstance(batch_states[0], SWAState):
            rs = batch_states[0]
            swa_base = (rs.position - n_total) - rs.window_beg
            for rsl in rs.cache.get_all_recurrent_layers().values():
                k_states, v_states = rsl.get_state_tensors()
                if k_states is None:
                    continue
                dev = k_states.device
                ext.paged_kv_compact(
                    k_states[rs.slot : rs.slot + 1],
                    v_states[rs.slot : rs.slot + 1],
                    get_zero_bt(dev), swa_base, get_src(dev),
                )

    # Keep page.sequence token IDs aligned for prefix caching
    seq = job.sequences[0]
    for k_pos, node_idx in enumerate(accepted_nodes):
        if k_pos == 0 or node_idx == k_pos:
            continue
        abs_p = base_kv_pos + k_pos
        pg = seq.allocated_pages[abs_p // PAGE_SIZE]
        pg.sequence[0, abs_p % PAGE_SIZE] = draft_tokens_list[node_idx - 1]
