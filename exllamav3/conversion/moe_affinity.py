"""
Affinity-weighted Hessians for block-sparse (MoE) experts, convert.py --moe_affinity_eps.

Calibration runs every expert on every token, so by default all experts of a layer share one gate/up Hessian
(H = sum_t x_t x_t^T over all tokens) and each down Hessian counts every token equally, although in inference an
expert only sees the tokens routed to it. With this option each expert e is quantized against

    H_e  ~  sum_t (eps + p_te / mean_t p_te) x_t x_t^T  =  (eps * mean_t p_te * sum_t x_t x_t^T + sum_t p_te x_t x_t^T) / mean_t p_te

where p_te is the weight the router gives expert e for token t when it selects it, and zero otherwise (scale does
not matter: the quantizer normalizes H and regularizes it relative to its diagonal). eps keeps every token in play,
so rarely routed experts still see the whole input distribution, at a small weight. The weights come from the
routing the model actually does rather than from the full distribution over experts: with a sigmoid or a flat
softmax router the latter barely distinguishes the selected experts from the rest.

  - down: the capture accumulates the weighted sum next to the plain one (Linear.capture_H, capture_row_w), and the
    two are combined after the capture pass (combine_down). Both are block-packed like the plain Hessian.
  - gate/up: one n x n matrix per expert does not fit (512 x 2560^2 fp32 is 13 GB per layer), so the capture keeps
    the plain shared Hessian plus all (expert input, routing) rows in host memory (BlockSparseMLP.forward), and
    quantize_gate_up builds the per-expert Hessians a wave of experts at a time just before quantizing them:
    H_e = (eps * mean_t p_te * H_shared + sum_t p_te x_t x_t^T) / N. Inputs are staged on GPU when they fit with
    VRAM headroom, and otherwise streamed in chunks from host memory.
"""
import threading
import torch
from ..modules.quant.exl3_lib import quantize as exl3_quantize
from ..modules.quant.exl3_lib.hessian_packed import unpack
from ..util.memory import host_memory_available

EXPERT_BATCH = 16
ROW_CHUNK = 32768
CHUNK_FP32_BYTES = 64 << 20


def make_store(eps: float):
    """Store passed to the capture forward as params["moe_affinity"]; one per capture thread"""
    return {
        "eps": eps,
        "layers": {},
    }


def merge_stores(stores: list):
    """Merge the stores of a multi-device capture into the first one"""
    main = stores[0]
    for other in stores[1:]:
        for key, st in other["layers"].items():
            m = main["layers"].get(key)
            if m is None:
                main["layers"][key] = st
                continue
            for f in ("x", "sel", "w"):
                m[f] += st[f]
            m["psum"] = m["psum"] + st["psum"].to(m["psum"].device if torch.is_tensor(m["psum"]) else "cpu")
            m["rows"] += st["rows"]
        other["layers"].clear()
    return main


def combine_down(capture_H: dict, eps: float):
    """Fold the affinity-weighted down Hessians into the plain ones. Returns the number of tensors combined."""
    n = 0
    for v in capture_H.values():
        v.pop("_h_aff_group", None)
        if "H_aff" not in v:
            continue
        s = float(v.pop("aff_sum"))
        H_aff = v.pop("H_aff")
        if s <= 0 or v["count"] == 0:
            continue
        v["H"].mul_(eps * s / v["count"]).add_(H_aff)
        v["count"] = (1.0 + eps) * s
        n += 1
    return n


def combine_down_parallel(captures: list[dict], eps: float) -> dict[str, float]:
    """
    Fold affinity-weighted down Hessians locally on each GPU BEFORE merging across GPUs.
    Because alpha * sum_g H_g + sum_g H_aff_g == sum_g (alpha * H_g + H_aff_g) for the shared
    scalar alpha = eps * sum_g(aff_sum_g) / sum_g(count_g), combining locally cuts cross-GPU
    and D2H Hessian transfer traffic in half and releases all H_aff buffers immediately.
    Returns {qmap: combined_count} for each qmap that was combined.
    """
    aff_qmaps = set()
    for cap in captures:
        for qmap, hd in cap.items():
            if "H_aff" in hd:
                aff_qmaps.add(qmap)
    if not aff_qmaps:
        return {}

    total_count = {q: 0 for q in aff_qmaps}
    total_s = {q: 0.0 for q in aff_qmaps}
    for cap in captures:
        q_list = []
        s_tensors = []
        for q in aff_qmaps:
            hd = cap.get(q)
            if hd is None:
                continue
            total_count[q] += hd["count"]
            if "aff_sum" in hd:
                q_list.append(q)
                s_tensors.append(hd["aff_sum"])
        if s_tensors:
            # One batched sync per GPU instead of one .item() per expert
            vals = torch.stack([t.float().reshape(()) for t in s_tensors]).cpu().tolist()
            for q, val in zip(q_list, vals):
                total_s[q] += float(val)

    alphas = {}
    combined_counts = {}
    for q in aff_qmaps:
        s = total_s[q]
        c = total_count[q]
        if s > 0.0 and c > 0:
            alphas[q] = eps * s / c
            combined_counts[q] = (1.0 + eps) * s

    # Combine locally on each device (async across GPUs) and immediately free H_aff / _h_aff_group
    for cap in captures:
        for q in aff_qmaps:
            hd = cap.get(q)
            if hd is None:
                continue
            hd.pop("_h_aff_group", None)
            hd.pop("aff_sum", None)
            H_aff = hd.pop("H_aff", None)
            alpha = alphas.get(q)
            if alpha is not None:
                hd["H"].mul_(alpha)
                if H_aff is not None:
                    hd["H"].add_(H_aff)

    return combined_counts


@torch.inference_mode()
def quantize_gate_up(module, linears: list, capture_H: dict, store: dict, quantize_fn, device, devices = None):
    """
    Quantize the gate and up projections of every block-sparse MLP in module whose capture went through the
    store, each expert against its own affinity-weighted Hessian. quantize_fn(linears, capture_H) quantizes a list
    of linears with the given Hessians. Returns the linears not handled here.
    """
    from ..modules.block_sparse_mlp import BlockSparseMLP
    eps = store["eps"]
    build_devices = [torch.device(d) for d in devices] if devices else [torch.device(device)]
    done = set()
    for m in module:
        if not isinstance(m, BlockSparseMLP) or m.key not in store["layers"]:
            continue
        st = store["layers"].pop(m.key)
        if not st["x"]:
            continue
        pending = {id(l) for l in linears}
        if m.gated:
            experts = [(e, (g, u)) for e, (g, u) in enumerate(zip(m.gates, m.ups)) if id(g) in pending and id(u) in pending]
        else:
            experts = [(e, (u,)) for e, u in enumerate(m.ups) if id(u) in pending]
        if not experts:
            continue
        shared_qmap = experts[0][1][0].qmap
        shared = capture_H[shared_qmap]
        H_shared = shared["H"].to(device, torch.float)
        if shared.get("packed"):
            H_shared = unpack(H_shared, shared["n"])
        H_shared /= shared["count"]
        p_mean = (st["psum"] / st["rows"]).to(device, torch.float)
        p_mean_list = p_mean.tolist()
        X_cpu = torch.cat(st["x"])
        S = torch.cat(st["sel"]).to(device)
        W = torch.cat(st["w"]).to(device)
        st = None
        n, d = X_cpu.shape[0], X_cpu.shape[1]

        # Pre-index all (token, weight) pairs by expert ID in one vectorized sort (1 sync instead of E)
        num_experts_total = len(p_mean_list)
        S_flat = S.reshape(-1).to(torch.long)
        W_flat = W.reshape(-1).float().clamp_min_(0)
        tok_flat = torch.arange(n, device = device, dtype = torch.long).unsqueeze(1).expand_as(S).reshape(-1)
        valid_mask = (S_flat >= 0) & (S_flat < num_experts_total)
        if not bool(valid_mask.all()):
            S_flat = S_flat[valid_mask]
            W_flat = W_flat[valid_mask]
            tok_flat = tok_flat[valid_mask]
        order = torch.argsort(S_flat, stable = False)
        S_sorted = S_flat.index_select(0, order)
        tok_sorted = tok_flat.index_select(0, order)
        w_sorted = W_flat.index_select(0, order)
        counts = torch.bincount(S_sorted, minlength = num_experts_total).tolist()
        offsets = [0] * (num_experts_total + 1)
        acc = 0
        for idx_e, c in enumerate(counts):
            acc += c
            offsets[idx_e + 1] = acc
        del S, W, S_flat, W_flat, tok_flat, valid_mask, order, S_sorted

        # Stage X on each GPU that has generous headroom (once per layer); otherwise stream chunks from host RAM
        x_bytes = X_cpu.numel() * X_cpu.element_size()
        X_by_dev = {}
        H_shared_by_dev = {}
        tok_by_dev = {}
        w_by_dev = {}
        need_cpu_stream = False
        for bd in build_devices:
            H_shared_by_dev[bd] = H_shared if bd == H_shared.device else H_shared.to(bd)
            stage_gpu = False
            if bd.type == "cuda":
                free_b, total_b = torch.cuda.mem_get_info(bd)
                x_headroom = max(16 << 30, total_b // 4) if exl3_quantize.NO_SWAP else max(6 << 30, total_b // 4)
                stage_gpu = x_bytes <= max(0, free_b - x_headroom) // 3
            if stage_gpu:
                X_by_dev[bd] = X_cpu.to(bd)
                tok_by_dev[bd] = tok_sorted if bd == tok_sorted.device else tok_sorted.to(bd)
                w_by_dev[bd] = w_sorted if bd == w_sorted.device else w_sorted.to(bd)
            else:
                X_by_dev[bd] = None
                need_cpu_stream = True
        tok_cpu = tok_sorted.cpu() if need_cpu_stream else None
        w_cpu = w_sorted.cpu() if need_cpu_stream else None
        del tok_sorted, w_sorted
        if not need_cpu_stream:
            X_cpu = None
        stream_note = " (streaming from host RAM)" if need_cpu_stream else ""
        print(f" -- Affinity Hessians: {m.key}, {len(experts)} experts, {n:,} rows, eps {eps}{stream_note}", flush = True)

        # Bound transient fp32 GEMM scratch (~2x CHUNK_FP32_BYTES for xc and xc * wc) regardless of hidden size
        row_chunk = max(1024, min(ROW_CHUNK, CHUNK_FP32_BYTES // max(d * 4, 1)))

        # Dynamic batch size with generous headroom: avoid pushing near VRAM or host RAM limits
        h_bytes = d * d * 4
        min_free = None
        min_total = None
        for bd in build_devices:
            if bd.type == "cuda":
                free_b, total_b = torch.cuda.mem_get_info(bd)
                min_free = free_b if min_free is None else min(min_free, free_b)
                min_total = total_b if min_total is None else min(min_total, total_b)
        if min_free is not None and exl3_quantize.NO_SWAP:
            headroom = max(16 << 30, min_total // 4)
            avail = max(0, min_free - headroom)
            per_dev_cap = max(8, min(len(experts), int((avail // 2) // max(h_bytes, 1))))
            batch_size = min(len(experts), per_dev_cap * len(build_devices))
        else:
            host_avail = host_memory_available()
            host_cap = int((host_avail // 8) // max(h_bytes, 1)) if host_avail is not None else EXPERT_BATCH
            batch_size = min(len(experts), max(EXPERT_BATCH, min(64 * len(build_devices), host_cap)))

        for b in range(0, len(experts), batch_size):
            batch = experts[b : b + batch_size]
            is_last_wave = (b + batch_size >= len(experts))
            n_devs = min(len(build_devices), len(batch))
            shards = [batch[i::n_devs] for i in range(n_devs)]
            shard_locals = [{} for _ in range(n_devs)]
            errors = []

            def build_shard(d_idx, dev, shard):
                try:
                    with torch.inference_mode():
                        Xd = X_by_dev[dev]
                        Hd_shared = H_shared_by_dev[dev]
                        tok_d = tok_by_dev.get(dev)
                        w_d = w_by_dev.get(dev)
                        d_local = shard_locals[d_idx]
                        for e, lins in shard:
                            p = p_mean_list[e]
                            s0, s1 = offsets[e], offsets[e + 1]
                            if p <= 0 or s1 == s0:
                                # Unrouted expert: retain the unweighted shared Hessian (matching
                                # combine_down) instead of emitting a zero/underflowed matrix that triggers q_fallback
                                H = Hd_shared.clone()
                            else:
                                B = torch.zeros((d, d), dtype = torch.float, device = dev)
                                for r in range(s0, s1, row_chunk):
                                    r_end = min(r + row_chunk, s1)
                                    if Xd is not None:
                                        ri = tok_d[r : r_end]
                                        xc = Xd.index_select(0, ri).float()
                                        wc = w_d[r : r_end].unsqueeze(1)
                                    else:
                                        ri = tok_cpu[r : r_end]
                                        xc = X_cpu.index_select(0, ri).to(dev).float()
                                        wc = w_cpu[r : r_end].to(dev).unsqueeze(1)
                                    B.addmm_((xc * wc).T, xc)
                                H = B.div_(n).add_(Hd_shared, alpha = eps * p)
                                del B
                            qmap = f"{shared_qmap}.aff{e}"
                            d_local[qmap] = {
                                "H": H if exl3_quantize.NO_SWAP else H.cpu(), "H_swap_device": dev, "first_key": lins[0].key, "count": 1, "finalized": False,
                                "num_total": 0, "inf_nan": torch.zeros(2, dtype = torch.long, device = dev), "device": dev,
                            }
                            del H
                except BaseException as exc:
                    errors.append(exc)

            if n_devs == 1:
                build_shard(0, build_devices[0], shards[0])
            else:
                threads = [
                    threading.Thread(target = build_shard, args = (d_idx, build_devices[d_idx], shards[d_idx]), daemon = True)
                    for d_idx in range(n_devs)
                ]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join()
            if errors:
                raise errors[0]

            local = {}
            for d_local in shard_locals:
                local.update(d_local)
            sub = []
            saved = []
            for e, lins in batch:
                qmap = f"{shared_qmap}.aff{e}"
                for lin in lins:
                    saved.append((lin, lin.qmap))
                    lin.qmap = qmap
                    sub.append(lin)
            if is_last_wave:
                X_cpu = None
                X_by_dev.clear()
                H_shared_by_dev.clear()
                tok_by_dev.clear()
                w_by_dev.clear()
                tok_cpu = None
                w_cpu = None
                del H_shared
            try:
                quantize_fn(sub, local)
            finally:
                for lin, q in saved:
                    lin.qmap = q
            done.update(id(l) for l in sub)
            del local
    return [l for l in linears if id(l) not in done]
