from __future__ import annotations
import os
import torch
from ..ext import exllamav3_ext as ext

# Kernel-fused issue/collect for decode-size split jobs (EXL3_MOE_SPLIT_FUSED=0 restores the
# cudaMemcpyAsync path for A/B testing)
_split_fused = os.environ.get("EXL3_MOE_SPLIT_FUSED", "1") != "0"

# EXL3_SPLIT_PROF=1: CUDA-event brackets around the fused issue enqueue and the collect
# wait+readback, reported as stream-time percentiles every ~2048 brackets. The collect
# bracket is the true exposed stall: it runs after the GPU's own expert work, so any time
# there is worker lateness the GPU could not hide.
_split_prof = bool(os.environ.get("EXL3_SPLIT_PROF"))
_sprof = {"issue": [], "wait": []}

def _sprof_wrap(kind, layer, fn):
    ev0 = torch.cuda.Event(enable_timing = True)
    ev1 = torch.cuda.Event(enable_timing = True)
    ev0.record()
    r = fn()
    ev1.record()
    recs = _sprof[kind]
    recs.append((layer, ev0, ev1))
    if kind == "wait" and len(recs) >= 2048:
        for k, rs in _sprof.items():
            ts = [(l, a.elapsed_time(b)) for l, a, b in rs if b.query()]
            if not ts:
                continue
            vals = sorted(t for _, t in ts)
            per_layer = {}
            for l, t in ts:
                s = per_layer.setdefault(l, [0.0, 0])
                s[0] += t; s[1] += 1
            worst = sorted(per_layer.items(), key = lambda kv: -kv[1][0] / kv[1][1])[:4]
            print(f" -- split prof [{k}] ({len(vals)} brackets, stream ms): "
                  f"med {vals[len(vals) // 2]:.3f} p90 {vals[int(len(vals) * 0.9)]:.3f} "
                  f"max {vals[-1]:.3f} | worst layers "
                  + " ".join(f"L{l}:{s / n:.3f}" for l, (s, n) in worst), flush = True)
            _sprof[k] = []
    return r

"""
Forward-path hooks are cpu_split_submit / cpu_offload_issue / cpu_split_combine, the
load-path hooks cpu_maybe_offload_load / cpu_maybe_split_load / cpu_post_load, plus
cpu_unload. The worker process itself lives in model/moe_cpu_host.py.
"""


# Directory of the saved expert frequency profiles; None = <user cache dir>/exllamav3/expert_stats
# (the test suite points it at a scratch directory so runs neither read nor leave profiles)
EXPERT_STATS_DIR = None


def _expert_stats_path(config, num_experts):
    """Per-model file for the routed-expert frequencies the dynamic placement collects, keyed on
    the model directory and the expert count (a stale or foreign profile only costs what the
    default identity placement costs anyway)"""
    import hashlib
    key = hashlib.sha1(f"{os.path.abspath(config.directory)}|{num_experts}".encode()).hexdigest()[:16]
    root = EXPERT_STATS_DIR
    if root is None:
        cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        root = os.path.join(cache, "exllamav3", "expert_stats")
    return os.path.join(root, key + ".json")


# Weight of the current session's recent hits against the long-run profile in the placement sweep, and what a sweep
# (128 or more decode steps) leaves of the long-run counts. The profile is what makes the GPU slice fit text it has
# not seen this session: on 36 prompts over six topics it left half as many hits on the CPU as counts that only
# remember the last few replies, and the recent share covers a topic the profile lacks
_RECENT_WEIGHT = 0.3
_LONG_DECAY = 0.99


def _expert_stats_load(config, num_experts):
    import json
    try:
        with open(_expert_stats_path(config, num_experts)) as f:
            d = json.load(f)
        return d.get("layers", {})
    except (OSError, ValueError):
        return {}


def save_expert_stats(infer_params):
    """Write every split module's decayed selection counts (in checkpoint expert order, undoing
    the load-time permutation) so the next load of this model starts from the hot/cold ranking
    instead of the arbitrary head/tail split. A session too short to have routed a meaningful
    sample keeps the file's previous entries (it must not overwrite a settled profile); the
    counts themselves are decayed, so the threshold is in decode steps, not hits"""
    import json, tempfile
    reg = getattr(infer_params, "moe_cpu_swap_modules", None)
    if not reg or reg[0]._split_step_count < _STATS_MIN_STEPS:
        return
    config = reg[0].config
    # The profiles are per expert count, which a draft component sharing the config needn't share
    by_count = {}
    for m in reg:
        if m._split_hist is None or getattr(m, "tid2eid_key", None):
            continue
        # Swap sweeps keep a long-run profile next to the decayed counts, promote-on-miss has only the latter
        long = getattr(m, "_split_long", None)
        hist = m._split_hist.tolist() if long is None else (long + m._split_hist.cpu() - m._split_folded).tolist()
        if sum(hist) <= 0.0:
            continue
        E = m.num_experts
        perm = m._split_perm or list(range(E))
        counts = [0.0] * E
        for r, c in enumerate(hist):
            counts[perm[r]] = c
        by_count.setdefault(E, {})[m.key] = counts
    for E, counted in by_count.items():
        layers = _expert_stats_load(config, E)
        layers.update(counted)
        path = _expert_stats_path(config, E)
        try:
            os.makedirs(os.path.dirname(path), exist_ok = True)
            fd, tmp = tempfile.mkstemp(dir = os.path.dirname(path), suffix = ".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump({"model_dir": os.path.abspath(config.directory), "layers": layers}, f)
            os.replace(tmp, path)
        except OSError as e:
            print(f" !! expert stats not saved ({path}): {e}")


@torch.inference_mode()
def run_pending_swap_sweeps(infer_params):
    """Run any pending dynamic-placement sweep (see BlockSparseMLP._split_swap_tick). Called
    by the generator when its job queue drains, so placement only ever changes between
    generations; safe no-op otherwise. The sweep updates the placement map, the hit
    histogram and the arena slots in place, and those are inference tensors (allocated under
    inference mode at load), so it must itself run under inference mode: the generator's
    cancel() and clear_queue() paths reach here outside any forward (issue #329)."""
    if not getattr(infer_params, "moe_cpu_swap_pending", False):
        return
    infer_params.moe_cpu_swap_pending = False
    reg = getattr(infer_params, "moe_cpu_swap_modules", None)
    if not reg:
        return
    reg[0]._split_sweep_layer_reset()
    # Quiesce every device holding a split layer, not just the current one: with a
    # multi-GPU layer split, worker jobs are issued from each device's stream, and their
    # completion is only guaranteed by the collect memop waits on those streams. A
    # single-device synchronize leaves other devices' jobs in flight while the sweep
    # rewrites arena slots. After the sync, every issued job's collect has completed, so
    # the ring is drained and the worker idle by construction.
    for d in sorted({m.device.index for m in reg if m.device is not None}):
        torch.cuda.synchronize(d)
    if os.environ.get("EXL3_MOE_CPU_SWAP_VERIFY"):
        for h in {m.cpu_host for m in reg}:
            for w in h._all_workers():
                assert int(w.v_jobs_head[0]) == int(w.v_jobs_tail[0]), \
                    "swap sweep: job ring not drained after all-device sync"
    # The budget bounds the time a sweep takes (two checkpoint reads per swap). It goes to the swaps that
    # move the most hits off the CPU, whatever layer they are in
    budget = int(os.environ.get("EXL3_MOE_CPU_SWAP_MAX", 128))
    swaps = [(gain, i, r_cold, r_hot) for i, m in enumerate(reg)
             for gain, r_cold, r_hot in m._split_sweep_candidates()]
    swaps.sort(key = lambda s: -s[0])
    chosen = {}
    for _, i, r_cold, r_hot in swaps[:budget]:
        chosen.setdefault(i, []).append((r_cold, r_hot))
    total = sum(m._split_sweep_layer(chosen.get(i, [])) for i, m in enumerate(reg))
    if total and os.environ.get("EXL3_MOE_CPU_SWAP_DEBUG"):
        print(f" -- expert swap sweep: {total} swaps", flush = True)


def register_split_module(infer_params, module):
    """Add a split module to the config's dynamic-placement registry. Its first entry drives the per-step hooks
    (_split_swap_tick), so a draft component sharing the config (an MTP head: loads first, drafts N times) goes last"""
    reg = getattr(infer_params, "moe_cpu_swap_modules", None)
    if reg is None:
        reg = []
        infer_params.moe_cpu_swap_modules = reg
        # A server killed with Ctrl-C never reaches unload: save what the session
        # learned at interpreter exit as well (a no-op after a normal unload, which
        # empties the registry; best effort, the CUDA tensors may already be gone)
        import atexit, weakref
        ref = weakref.ref(infer_params)
        def _save_at_exit():
            ip = ref()
            if ip is None:
                return
            try:
                save_expert_stats(ip)
            except Exception:
                pass
        atexit.register(_save_at_exit)
    reg.append(module)
    reg.sort(key = lambda m: m.cpu_component != "text")


_STATS_SAVE_INTERVAL = 4096   # decode steps between writes of the expert frequency profile
_STATS_MIN_STEPS = 64         # decode steps a session needs before its profile is worth keeping
# The GPU is driven through WDDM: Windows, or WSL2 (whose GPU paravirtualization shows up as /dev/dxg)
_WDDM = os.name == "nt" or os.path.exists("/dev/dxg")
# Promotions issued per step over all layers (and as many demotions), EXL3_MOE_CPU_PROMOTE_BUDGET. A transfer costs
# host time and copies on the promotion stream, and pays off in worker experts later steps no longer route, so the
# best value grows with the cost of a worker expert. Lower under WDDM, which runs streams in submission order: each
# transfer's copies queue ahead of the next draft forward
_PROMOTE_BUDGET = max(0, int(os.environ.get("EXL3_MOE_CPU_PROMOTE_BUDGET", 3 if _WDDM else 6)))
_PROMOTE_RATIO = 1.5        # a miss is promoted when its decayed count is this many times the victim's
_PROMOTE_DECAY = 0.98       # per-step decay of the hit counts


class _PromoteState:
    """Promote-on-miss bookkeeping over every split module with spares, as [modules, experts] host
    tensors so one step is a few vector ops: the hit-count snapshots (pinned, one device-to-host copy
    and one event per device per step), the previous snapshot, the placement map mirror and the
    in-flight mask. Per module, the free slot lists and the transfers in flight stay Python lists"""

    def __init__(self, modules):
        self.head = modules[0]
        # Grouped by device, so each device's modules are one contiguous block of rows
        self.modules = sorted(
            (m for m in modules if m._split_spares and m._split_pending is not None),
            key = lambda m: torch.device(m.device).index or 0
        )
        n = len(self.modules)
        e = max(m.num_experts for m in self.modules)
        import numpy as np
        # The step's arithmetic is numpy over small arrays: a torch CPU op opens an OpenMP region, and
        # with the host confined to its reserved cores beside the worker's pinned threads
        # (EXL3_MOE_HOST_CORES) that region costs tens of milliseconds
        self.first = np.array([m.cpu_split_first for m in self.modules], dtype = np.int64).reshape(n, 1)
        self.mp = np.full((n, e), 1 << 30, dtype = np.int64)
        for i, m in enumerate(self.modules):
            self.mp[i, :m.num_experts] = m._split_mp
        self.snap = torch.zeros((n, e), dtype = torch.float).pin_memory()
        self.snap_np = self.snap.numpy()
        self.prev = np.zeros((n, e), dtype = np.float32)
        self.busy = np.zeros((n, e), dtype = bool)
        self.devices = sorted({torch.device(m.device).index or 0 for m in self.modules})
        self.snap_ev = {}
        self.stats = dict(routed = 0, missed = 0, steps = 0, ms = 0.0)
        # Per device, the modules' hit counts become row views of one [rows, experts] tensor (the
        # issue kernels keep writing them in place), so the snapshot and the decay are one call each
        self.hists = {}
        for d in self.devices:
            rows = [i for i, m in enumerate(self.modules) if (torch.device(m.device).index or 0) == d]
            a, b = rows[0], rows[-1] + 1
            hist = torch.zeros((b - a, e), dtype = torch.float, device = self.modules[a]._split_hist.device)
            for i in rows:
                m = self.modules[i]
                hist[i - a, :m.num_experts].copy_(m._split_hist)
                m._split_hist = hist[i - a, :m.num_experts]
            self.hists[d] = (a, b, hist)
        for m in self.modules:
            m._split_snap = None          # the per-module snapshot is superseded by the shared one
        # Landed map updates: (router id, slot) pairs staged in pinned memory and uploaded with one non-blocking copy
        # per device (a pageable copy would wait for the queued pass). A (module, expert) lands at most once per pass,
        # so n * e pairs always fit; land_ev keeps the staging until the previous upload has run
        self.land = torch.empty((n * e, 2), dtype = torch.long).pin_memory()
        self.land_np = self.land.numpy()
        self.land_ev = []
        self.decide_rows = None           # rows of the pass awaiting its decide (see promote_tick)


def promote_tick(ip):
    """Promote-on-miss decide for the last pass. The generator calls this once a verify pass is queued, so the host
    work overlaps the GPU's; a pass nobody ticks (prefill, a driver without a generator) is decided at the start of
    the next pass, ahead of its landing"""
    ps = getattr(ip, "moe_cpu_promote_state", None)
    if ps is None or ps.decide_rows is None:
        return
    rows, ps.decide_rows = ps.decide_rows, None
    _split_promote_decide(ps, rows)


def _split_promote_land(ip, modules):
    """(1) of the promote-on-miss step for every split module (called from the first module's submit, before any
    layer's selection translate of the pass). Transfers that landed take effect in the map, on the compute stream
    ahead of this pass's translate kernels; the slot they vacated is free from this pass on, since nothing maps to it
    any more. Returns the step state"""
    import time
    t0 = time.perf_counter()
    ps = getattr(ip, "moe_cpu_promote_state", None)
    if ps is None or ps.head is not modules[0]:
        ps = ip.moe_cpu_promote_state = _PromoteState(modules)
    verify = os.environ.get("EXL3_MOE_CPU_PROMOTE_VERIFY")
    n = 0
    uploads = {}                          # device -> [(module, first pair, end pair)], contiguous per device
    for i, m in enumerate(ps.modules):
        if not m._split_pending:
            continue
        keep, idx, val = [], [], []
        for t in m._split_pending:
            if not t["ev"].query():
                keep.append(t)
                continue
            r = t["r"]
            if t["kind"] == "p":
                m._split_mp[r] = t["gpu"]
                m._split_free_cpu.append(t["cpu"])
                m._split_promo_n += 1
            else:
                m._split_mp[r] = m.cpu_split_first + t["cpu"]
                m._split_free_gpu.append(t["gpu"])
                m._split_demo_n += 1
            idx.append(r)
            val.append(m._split_mp[r])
            ps.busy[i, r] = False
            if verify:
                _split_promote_verify(m, t)
        m._split_pending = keep
        if idx:
            ps.mp[i, idx] = val
            if n == 0:
                for ev in ps.land_ev:
                    ev.synchronize()
            ps.land_np[n:n + len(idx), 0] = idx
            ps.land_np[n:n + len(idx), 1] = val
            uploads.setdefault(torch.device(m.device), []).append((m, n, n + len(idx)))
            n += len(idx)
    if uploads:
        ps.land_ev = []
    for dev, parts in uploads.items():
        a, b = parts[0][1], parts[-1][2]
        with torch.cuda.device(dev):
            up = ps.land[a:b].to(dev, non_blocking = True)
            for m, ma, mb in parts:
                m._split_map.index_copy_(0, up[ma - a:mb - a, 0], up[ma - a:mb - a, 1])
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(dev))
            ps.land_ev.append(ev)
    if os.environ.get("EXL3_MOE_CPU_SWAP_DEBUG"):
        ps.stats["ms"] += time.perf_counter() - t0
    return ps


def _split_promote_decide(ps, rows):
    """(2)-(4) of the promote-on-miss step, once per pass after its launches (promote_tick). (2) The previous
    pass's hit counts (snapshotted to pinned memory) name the routed experts; those the worker computed are the
    misses. (3) The misses, ranked by count over all layers, take free GPU slots of their layer when their count
    clears the layer's least-used unrouted resident's by _PROMOTE_RATIO, up to _PROMOTE_BUDGET per pass: the block is
    copied from the arena on the promotion stream, ordered after everything the compute stream had enqueued (the
    slot's last reader was a previous pass). (4) The worker slots promotions freed take the least-used unrouted
    residents, copied out on the promotion stream; the map flips once the copy has landed (_split_promote_land).
    Every transfer leaves the expert live where it was until its copy is complete, so a route always finds valid
    weights. Prefill-size passes return early so prompt chunks neither snapshot nor decay decode hit counts."""
    if rows >= ps.modules[0].cpu_host.stream_min_rows:
        return
    import time
    t0 = time.perf_counter()
    debug = os.environ.get("EXL3_MOE_CPU_SWAP_DEBUG")
    # (2) last pass's routes: the snapshots land, the next ones go out
    have = bool(ps.snap_ev)
    for ev in ps.snap_ev.values():
        ev.synchronize()
    if have:
        cur = ps.snap_np.copy()
        routed = cur - ps.prev * _PROMOTE_DECAY > 0.5
        ps.prev = cur
    for d, (a, b, hist) in ps.hists.items():
        with torch.cuda.device(d):
            ps.snap[a:b].copy_(hist, non_blocking = True)
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(d))
            ps.snap_ev[d] = ev
            hist.mul_(_PROMOTE_DECAY)
    if have:
        import numpy as np
        resident = ps.mp < ps.first
        quiet = resident & ~routed & ~ps.busy                 # demotion candidates
        inf = np.full(ps.prev.shape, np.inf, dtype = np.float32)
        victim = np.maximum(np.where(quiet, ps.prev, inf).min(axis = 1), 1.0)   # [n]
        misses = routed & ~resident & ~ps.busy
        if debug:
            ps.stats["routed"] += int(routed.sum())
            ps.stats["missed"] += int((routed & ~resident).sum())
        # (3) promotions: the misses that clear the ratio, best counts first, one per layer per step
        ok = misses & (ps.prev >= _PROMOTE_RATIO * victim.reshape(-1, 1))
        if ok.any():
            score = np.where(ok, ps.prev, -1.0).reshape(-1)
            order = np.argsort(-score)[:_PROMOTE_BUDGET * 4]
            seen = set()
            for flat in order.tolist():
                if score[flat] < 0 or len(seen) >= _PROMOTE_BUDGET:
                    break
                i, r = divmod(flat, ps.mp.shape[1])
                m = ps.modules[i]
                if i in seen or not m._split_free_gpu:
                    continue
                host, first = m.cpu_host, m.cpu_split_first
                c = m._split_mp[r] - first
                if not host.promote_ready(m.cpu_layer_idx, c):
                    continue
                g = m._split_free_gpu.pop()
                dev = torch.device(m.device)
                with torch.cuda.device(dev):
                    host.promo_stream(dev).wait_stream(torch.cuda.current_stream(dev))
                    ev = host.promote_expert(m.cpu_layer_idx, c, _split_slot_linears(m, g))
                m._split_pending.append(dict(kind = "p", r = r, gpu = g, cpu = c, ev = ev))
                ps.busy[i, r] = True
                seen.add(i)
        # (4) demotions into the worker slots promotions freed: the least-used unrouted residents
        for i, m in enumerate(ps.modules):
            k = len(m._split_free_cpu)
            if not k:
                continue
            cand = np.where(quiet[i], ps.prev[i], inf[i])
            rs = np.argsort(cand)[:k]
            host, first = m.cpu_host, m.cpu_split_first
            dev = torch.device(m.device)
            for r in rs.tolist():
                if cand[r] == np.inf or not m._split_free_cpu:
                    break
                c = m._split_free_cpu.pop()
                if not host.promote_ready(m.cpu_layer_idx, c):
                    m._split_free_cpu.append(c)
                    break
                g = m._split_mp[r]
                with torch.cuda.device(dev):
                    host.promo_stream(dev).wait_stream(torch.cuda.current_stream(dev))
                    ev = host.demote_expert(m.cpu_layer_idx, c, _split_slot_linears(m, g))
                m._split_pending.append(dict(kind = "d", r = r, gpu = g, cpu = c, ev = ev))
                ps.busy[i, r] = True
    if debug:
        st = ps.stats
        st["steps"] += 1
        st["ms"] += time.perf_counter() - t0
        if ps.head._split_step_count % 128 == 0:
            p = sum(m._split_promo_n for m in ps.modules)
            d = sum(m._split_demo_n for m in ps.modules)
            pend = sum(len(m._split_pending) for m in ps.modules)
            print(f" -- promote-on-miss: step {ps.head._split_step_count}, {p} promotions, {d} demotions, {pend} in flight; "
                  f"last {st['steps']} steps: {st['routed'] / st['steps']:.1f} routed/step, "
                  f"{st['missed'] / st['steps']:.1f} on the CPU ({100 * (1 - st['missed'] / max(st['routed'], 1)):.1f}% hit), "
                  f"hook {1000 * st['ms'] / st['steps']:.2f} ms/step", flush = True)
            st.update(routed = 0, missed = 0, steps = 0, ms = 0.0)


def _split_slot_linears(m, g):
    """(gate or None, up, down) Linear modules of GPU slot g"""
    return ((m.gates[g].inner if m.gated else None), m.ups[g].inner, m.downs[g].inner)


def _split_promote_verify(m, t):
    """EXL3_MOE_CPU_PROMOTE_VERIFY: a landed transfer's destination against the checkpoint: a
    promotion's GPU slot tensors, a demotion's arena bytes (packed) and aux copies"""
    from ..model.moe_cpu_host import _copy_repacked
    stc = m.config.stc
    full_g, full_u, full_d = m._split_saved_lists_ref()
    r = t["r"]
    host = m.cpu_host
    torch.cuda.synchronize()
    projs = ([("g", full_g, m.gates)] if m.gated else []) + [("u", full_u, m.ups), ("d", full_d, m.downs)]
    if t["kind"] == "p":
        for _, full, lin in projs:
            dst = lin[t["gpu"]].inner
            key = full[r].key
            for tname, live in (("trellis", dst.trellis), ("suh", dst.suh), ("svh", dst.svh)):
                fresh = stc.get_tensor(key + "." + tname, live.device, float2half = tname != "trellis")
                assert torch.equal(fresh, live), f"promote verify failed: {key}.{tname}"
        return
    spec = host.specs[m.cpu_layer_idx]
    layout, _ = host._stream_layout(spec)
    aux = host.aux[m.cpu_layer_idx]
    if host.num_workers == 1:
        eb = spec["expert_bytes"]
        ci, off = host.layer_blocks[m.cpu_layer_idx][t["cpu"]]
        arena = host.arena_views[ci][off // 2 : (off + eb) // 2]
        locs = host.layer_auxloc[m.cpu_layer_idx][t["cpu"]]
        for li, name, lin, o, nb in host._promo_parts(m.cpu_layer_idx, _split_slot_linears(m, t["gpu"])):
            key = [f for n_, f, _ in projs if n_ == name][0][r].key
            fresh = stc.get_tensor(key + ".trellis", "cpu").view(torch.int16)
            packed = torch.empty_like(fresh)
            group, planar = layout[("g", "u", "d").index(name)]
            _copy_repacked(packed, fresh, group, planar)
            got = arena[o // 2 : (o + nb) // 2].view(fresh.shape)
            assert torch.equal(got, packed), f"demote verify failed: {key}.trellis (arena)"
            for j, an in enumerate(("suh", "svh", "bias")):
                lst = aux.get(f"{an}_{name}")
                if lst is None or lst[t["cpu"]] is None:
                    continue
                fr = stc.get_tensor(key + "." + an, "cpu", optional = an == "bias", float2half = True)
                if fr is None:
                    continue
                assert torch.equal(lst[t["cpu"]].cpu(), fr), f"demote verify failed: {key}.{an} (aux)"
                lc, lo, ln = locs[li][j]
                assert torch.equal(host.arena_views[lc][lo // 2 : (lo + ln) // 2], fr.view(torch.int16).view(-1)), \
                    f"demote verify failed: {key}.{an} (arena)"
    else:
        ns = spec["nsplit"]
        for wi, w in enumerate(host._all_workers()):
            c0, c1 = ns["slices"][wi]
            t0, t1 = c0 // 16, c1 // 16
            eb_w = ns["w_expert_bytes"][wi]
            pb_w = ns["w_proj_bytes"][wi]
            ci, off = w.layer_blocks[m.cpu_layer_idx][t["cpu"]]
            arena = w.arena_views[ci][off // 2 : (off + eb_w) // 2]
            locs = w.layer_auxloc[m.cpu_layer_idx][t["cpu"]]
            for li, name, lin, _, _ in host._promo_parts(m.cpu_layer_idx, _split_slot_linears(m, t["gpu"])):
                pi = ("g", "u", "d").index(name)
                po_w = 0 if name == "g" else (pb_w[0] if name == "u" else pb_w[0] + pb_w[1])
                nb_w = pb_w[pi]
                key = [f for n_, f, _ in projs if n_ == name][0][r].key
                fresh_full = stc.get_tensor(key + ".trellis", "cpu").view(torch.int16)
                fresh = fresh_full[t0:t1, :, :] if name == "d" else fresh_full[:, t0:t1, :].contiguous()
                packed = torch.empty_like(fresh)
                group, planar = layout[pi]
                _copy_repacked(packed, fresh, group, planar)
                got = arena[po_w // 2 : (po_w + nb_w) // 2].view(fresh.shape)
                assert torch.equal(got, packed), f"demote verify failed: {key}.trellis (worker {wi})"
                for j, an in enumerate(("suh", "svh", "bias")):
                    loc = locs[li][j]
                    if loc is None:
                        continue
                    fr = stc.get_tensor(key + "." + an, "cpu", optional = an == "bias", float2half = True)
                    if fr is None:
                        continue
                    if (name != "d" and an in ("svh", "bias")) or (name == "d" and an == "suh"):
                        fr = fr[c0:c1].contiguous()
                    lc, lo, ln = loc
                    assert torch.equal(w.arena_views[lc][lo // 2 : (lo + ln) // 2], fr.view(torch.int16).view(-1)), \
                        f"demote verify failed: {key}.{an} (worker {wi})"


def _resolve_layer_split_k(ip, config, comp: str, layer_key: str, default_k: int, num_experts: int, topk: int) -> int:
    """Optional per-layer non-uniform CPU split count, preserving total budget (N_layers * default_k).

    Controlled by:
      - EXL3_MOE_CPU_SPLIT_MAP=/path/to/map.json  (explicit {layer_key: split_k})
      - EXL3_MOE_CPU_SPLIT_AUTO=freq | equal | equal:<batch>  (auto-derived from routing stats)
      - EXL3_MOE_CPU_SPLIT_MIN / EXL3_MOE_CPU_SPLIT_MAX  (optional per-layer bounds)
    Returns default_k unchanged when neither env var is set or for non-main components."""
    if default_k <= 0 or comp != "text":
        return default_k
    map_path = os.environ.get("EXL3_MOE_CPU_SPLIT_MAP", "").strip()
    auto_mode = os.environ.get("EXL3_MOE_CPU_SPLIT_AUTO", "").strip().lower()
    if not map_path and auto_mode in ("", "0", "false", "off", "uniform"):
        return default_k

    min_k = max(0, int(os.environ.get("EXL3_MOE_CPU_SPLIT_MIN", 0)))
    max_k = min(num_experts - 1, int(os.environ.get("EXL3_MOE_CPU_SPLIT_MAX", num_experts - 1)))
    stats_path = os.environ.get("EXL3_MOE_CPU_SPLIT_STATS", "").strip()
    cache_key = (comp, default_k, num_experts, map_path, auto_mode, min_k, max_k, stats_path)
    cached = getattr(ip, "_moe_cpu_split_per_layer", None)
    if cached is None or cached[0] != cache_key:
        import json
        per_layer = {}
        if map_path:
            raw = json.load(open(map_path))
            per_layer = {k: max(0, min(num_experts - 1, int(v))) for k, v in raw.items()}
            print(f" -- CPU split per-layer map loaded ({len(per_layer)} layers): {map_path}")
        else:
            if stats_path and os.path.exists(stats_path):
                raw = json.load(open(stats_path))
                stats = raw["layers"] if isinstance(raw, dict) and isinstance(raw.get("layers"), dict) else raw
            else:
                stats = _expert_stats_load(config, num_experts)
            valid = {
                k: c for k, c in stats.items()
                if isinstance(c, list) and len(c) == num_experts and sum(c) > 0
            }
            if valid:
                n_layers = len(valid)
                total_cpu = n_layers * min(default_k, num_experts - 1)
                eff_min = min(min_k, max_k)
                p_map = {}
                for k, counts in valid.items():
                    tot = float(sum(counts))
                    p_map[k] = sorted((c / tot for c in counts), reverse = True)

                if auto_mode == "freq":
                    # Global top-frequency allocation: keep the (N * E - total_cpu) hottest (layer, expert) pairs on GPU
                    per_layer = {k: eff_min for k in valid}
                    rem = total_cpu - n_layers * eff_min
                    if rem > 0:
                        cold_cands = []
                        for k, p in p_map.items():
                            for c_idx in range(eff_min, max_k):
                                cold_cands.append((p[num_experts - 1 - c_idx], k))
                        cold_cands.sort(key = lambda x: x[0])
                        for _, k in cold_cands[:rem]:
                            per_layer[k] += 1
                elif auto_mode.startswith("equal"):
                    # Discrete minimax water-filling: equalize expected unique CPU experts per pass across layers
                    import heapq
                    parts = auto_mode.split(":")
                    batch = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 8
                    sels = max(1, batch * max(1, topk))
                    per_layer = {k: eff_min for k in valid}
                    cur = {
                        k: sum(1.0 - (1.0 - pe) ** sels for pe in p_map[k][num_experts - eff_min:])
                        for k in valid
                    }
                    rem = total_cpu - n_layers * eff_min
                    heap = []
                    for k in valid:
                        if per_layer[k] < max_k:
                            pe = p_map[k][num_experts - 1 - per_layer[k]]
                            heapq.heappush(heap, (cur[k] + (1.0 - (1.0 - pe) ** sels), k))
                    for _ in range(max(0, rem)):
                        if not heap:
                            break
                        new_val, k = heapq.heappop(heap)
                        cur[k] = new_val
                        per_layer[k] += 1
                        if per_layer[k] < max_k:
                            pe = p_map[k][num_experts - 1 - per_layer[k]]
                            heapq.heappush(heap, (cur[k] + (1.0 - (1.0 - pe) ** sels), k))
                else:
                    print(f" !! Unknown EXL3_MOE_CPU_SPLIT_AUTO={auto_mode!r}; using uniform split={default_k}")

                if per_layer:
                    vals = sorted(per_layer.values())
                    print(
                        f" -- CPU split auto-allocation ({auto_mode}, budget={sum(vals)} across {len(vals)} layers): "
                        f"min={vals[0]}, median={vals[len(vals)//2]}, max={vals[-1]}"
                    )
        ip._moe_cpu_split_per_layer = (cache_key, per_layer)
        cached = ip._moe_cpu_split_per_layer
    return int(cached[1].get(layer_key, default_k))


def cpu_budget(infer_params) -> tuple[int, int]:
    """CPU expert budget of the component being loaded (infer_params.moe_cpu_component), as (whole layers, tail
    experts per layer): the main model's own settings, or the draft ones for any other component sharing the config
    (an MTP head), which may have a different number of experts per layer"""
    draft = getattr(infer_params, "moe_cpu_component", "text") != "text"
    return (
        int(getattr(infer_params, "draft_moe_cpu_offload" if draft else "moe_cpu_offload", 0) or 0),
        int(getattr(infer_params, "draft_moe_cpu_split" if draft else "moe_cpu_split", 0) or 0),
    )


def trellis_rate(tile_width: int):
    """Bitrate of an EXL3 trellis from its tile width (last dim): an integer 1..8 for 16 * K, a
    half-integer 1.5 / 2.5 / 3.5 for 16 * K + 8, None for anything the CPU kernels don't take"""
    K, rem = divmod(tile_width, 16)
    if rem == 0 and 1 <= K <= 8:
        return K
    if rem == 8 and 1 <= K <= 3:
        return K + 0.5
    return None


_EXCLUSIVE = "moe_cpu_split and moe_cpu_offload are mutually exclusive within a component: the split offloads a " \
    "slice of every eligible layer's experts, whole-layer offload takes entire layers — pick one"


# Gated activations the CPU worker implements (gateless experts take relu2)
_CPU_GATED_ACTS = ("silu", "gelu", "swiglu_oai", "swiglu_softcap")


class BlockSparseMLP_CPU:

    def _cpu_incompatible(self, split: bool) -> str | None:
        """Why the CPU worker cannot take this layer's routed experts, as far as the module's own
        configuration tells (the checkpoint probes in load_cpu_offload / load_cpu_split cover the
        rest); None when nothing here rules it out"""
        sliced = self.num_local_experts is not None and self.num_local_experts != self.num_experts
        if sliced or (split and self.routing_first is not None):
            return "the layer holds a slice of its experts"
        if not (self.activation_fn in _CPU_GATED_ACTS if self.gated else self.activation_fn in ("relu2", "clamped_relu2")):
            return f"the {self.activation_fn} activation of {'gated' if self.gated else 'gateless'} experts " \
                   f"is not implemented on the CPU"
        return None

    def _cpu_skip_warn(self, mode: str, reason: str):
        """Report a requested offload the layer's configuration rules out. Once per component and
        reason: these hold for every layer of a model alike"""
        ip = self.config.infer_params
        tag = (getattr(ip, "moe_cpu_component", "text"), mode, reason)
        warned = getattr(ip, "moe_cpu_skip_warned", ())
        if tag not in warned:
            ip.moe_cpu_skip_warned = (*warned, tag)
            print(f" !! {self.key}: {reason}, CPU {mode} skipped (and for every other layer like it)")

    def _cpu_init_state(self):
        self._split_spares = 0
        self._split_pending = None
        self._split_submit_rows = 0
        self.cpu_offload = False
        self.cpu_split_first = None   # split offload: first CPU-resident (tail) expert index
        self._split_map = None        # dynamic placement: router id -> physical slot

    def cpu_maybe_offload_load(self, device, **kwargs) -> bool:
        """Whole-layer offload claim: when the budget allows and the layer is eligible,
        register the routed experts with the CPU worker instead of loading them; the caller
        skips its GPU load entirely on True."""
        ip = self.config.infer_params
        comp = getattr(ip, "moe_cpu_component", "text")
        budget, split_k = cpu_budget(ip)
        assert not (budget and split_k), _EXCLUSIVE
        if (
            budget > 0 and
            ip.moe_cpu_offload_assigned.get(comp, 0) < budget and
            device is not None and torch.device(device).type == "cuda"
        ):
            reason = self._cpu_incompatible(split = False)
            if reason is not None:
                self._cpu_skip_warn("offload", reason)
            elif self.load_cpu_offload(device, **kwargs):
                ip.moe_cpu_offload_assigned[comp] = ip.moe_cpu_offload_assigned.get(comp, 0) + 1
                return True

        return False

    def cpu_maybe_split_load(self, device, **kwargs):
        """Per-layer expert split registration (EXL3_MOE_CPU_SPLIT = tail experts per layer
        on the CPU worker): shrinks the module to its GPU slice; the caller's normal load
        then loads that slice."""
        ip = self.config.infer_params
        # Registration shrinks the module to its GPU slice, then the normal load below loads
        # that slice. The component's setting in infer_params is authoritative (the
        # EXL3_MOE_CPU_SPLIT env is the main model's construction-time default)
        comp = getattr(ip, "moe_cpu_component", "text")
        budget, split_k = cpu_budget(ip)
        assert not (budget and split_k), _EXCLUSIVE
        split_k = _resolve_layer_split_k(ip, self.config, comp, self.key, split_k, self.num_experts, self.num_experts_per_tok)
        split_layers = int(os.environ.get("EXL3_MOE_CPU_SPLIT_LAYERS", 0))
        if split_layers and getattr(ip, "moe_cpu_split_assigned", 0) >= split_layers:
            split_k = 0
        # The split keeps at least one expert on the GPU (the module's GPU slice cannot be
        # empty); a larger request is capped rather than silently turning the split off
        if split_k >= self.num_experts > 1:
            capped = getattr(ip, "moe_cpu_split_capped", ())
            if comp not in capped:
                ip.moe_cpu_split_capped = (*capped, comp)
                print(f" !! {self.key}: CPU split of {split_k} experts exceeds the layer's {self.num_experts} "
                      f"routed experts, capped to {self.num_experts - 1} (whole layers go to the CPU with the "
                      f"layer offload instead)")
            split_k = self.num_experts - 1
        if (
            0 < split_k < self.num_experts and
            self.cpu_split_first is None and
            device is not None and torch.device(device).type == "cuda"
        ):
            reason = self._cpu_incompatible(split = True)
            if reason is not None:
                self._cpu_skip_warn("split", reason)
            elif self.load_cpu_split(device, split_k, **kwargs):
                ip.moe_cpu_split_assigned = getattr(ip, "moe_cpu_split_assigned", 0) + 1

    def cpu_post_load(self):
        """After the module's tensors load on a CUDA device: apply the split placement
        permutation to the router-side tensors, and set up dynamic placement state."""
        # Split placement permutation: move the router (and per-expert routing tensors)
        # into the same hot-to-cold expert order the weight lists were rearranged into.
        # gate_tensor is (hidden, E), logits = y @ W: permute columns
        if self.cpu_split_first is not None and self._split_perm is not None:
            if self.routing_gate is not None:
                ig = self.routing_gate.inner
                perm_t = torch.tensor(self._split_perm, device = ig.weight.device)
                ig.weight = ig.weight[:, perm_t].contiguous()
                if getattr(ig, "bias", None) is not None:
                    ig.bias = ig.bias[perm_t].contiguous()
            else:
                perm_t = torch.tensor(self._split_perm, device = self.device)
            if self.e_score_correction_bias is not None:
                self.e_score_correction_bias = self.e_score_correction_bias[
                    perm_t.to(self.e_score_correction_bias.device)].contiguous()
            if self.per_expert_scale is not None:
                self.per_expert_scale = self.per_expert_scale[
                    perm_t.to(self.per_expert_scale.device)].contiguous()
        # Dynamic placement state: router->physical-slot map (identity start), decayed
        # selection counts, and the shared module registry the sweep walks. The first
        # registered module owns the step counter
        if self.cpu_split_first is not None and getattr(self, "_split_dynamic", False):
            dev = torch.device(self.device)
            first, spares = self.cpu_split_first, self._split_spares
            # Physical ids: [0, first) the GPU slots, first + i the worker's expert i. The spares'
            # experts start in their worker slots, their GPU slots free
            mp = [r if r < first - spares else first + (r - (first - spares)) for r in range(self.num_experts)]
            self._split_map = torch.tensor(mp, dtype = torch.long, device = dev)
            self._split_hist = torch.zeros(self.num_experts, dtype = torch.float, device = dev)
            # Long-run counts in router order, from the saved profile on, and the part of _split_hist they
            # already hold (see _split_sweep_candidates)
            self._split_long = self._split_folded = None
            if not spares:
                profile = self._split_profile or [0.0] * self.num_experts
                self._split_long = torch.tensor(profile, dtype = torch.float)
                self._split_folded = torch.zeros(self.num_experts, dtype = torch.float)
            self._split_selcpu_t = None
            self._swap_tick_count = 0      # steps since the last placement sweep (the sweep zeroes it)
            self._split_step_count = 0     # steps since load: the profile save gates on this one
            if spares:
                self._split_mp = mp
                self._split_free_gpu = list(range(first - spares, first))
                self._split_free_cpu = []
                self._split_pending = []        # in-flight transfers: dict(kind, r, gpu, cpu, ev)
                self._split_busy = set()        # router ids with a transfer in flight
                self._split_promo_n = 0
                self._split_demo_n = 0
            register_split_module(self.config.infer_params, self)

    def cpu_unload(self):
        if self.cpu_split_first is not None:
            host = getattr(self, "cpu_host", None)
            if host is not None:
                # The generator waits on the compute stream only: a pass's transfers can still be running
                host.promo_drain()
                host.unregister()
            (self.gates, self.ups, self.downs, self.modules,
             self.num_local_experts, self.routing_first, self.routing_last) = self._split_saved
            self._split_saved = None
            self.cpu_split_first = None
            self._split_prefill_gpu_counts = None
            if self._split_map is not None:
                reg = getattr(self.config.infer_params, "moe_cpu_swap_modules", None)
                if reg is not None and self in reg:
                    # The first module of a component to go saves, while the registry still holds every component
                    # (a draft component sharing the config may unload before or after the main model)
                    if next(m for m in reg if m.cpu_component == self.cpu_component) is self:
                        save_expert_stats(self.config.infer_params)
                    reg.remove(self)
                self._split_map = None
                self._split_hist = None
                self._split_long = self._split_folded = None
                self._split_pending = None
                self.config.infer_params.moe_cpu_promote_state = None
        if self.cpu_offload:
            host = getattr(self, "cpu_host", None)
            if host is not None:
                host.unregister()
            # Release this layer's slot in the component's offload budget so a reload of the
            # same config can claim it again
            asn = self.config.infer_params.moe_cpu_offload_assigned
            comp = getattr(self, "cpu_component", "text")
            if isinstance(asn, dict) and asn.get(comp, 0) > 0:
                asn[comp] -= 1
        self.cpu_offload = False
        self.cpu_host = None

    def cpu_split_submit(self, y, bsz, selected_experts, routing_weights):
        """Hand the tail experts' share of the routed sum to the worker. Returns
        (cpu_partial, cpu_pending): decode-size batches use the two-phase issue/collect so
        the flag waits land AFTER the caller's GPU expert work (cpu_split_combine collects);
        big prefill batches take the single-phase streamed path, which overlaps internally.
        Expert ids ship in the worker's local range with -1 sentinels for GPU-resident
        picks."""
        self._split_prefill_gpu_counts = None
        if self._split_map is not None:
            self._split_submit_rows = bsz
            self._split_swap_tick()
            if self._split_spares and bsz >= self.cpu_host.stream_min_rows and self._split_pending:
                # The streamed prefill's stager reads worker slots a demotion may still be writing:
                # let the transfers land first (a prefill step is long anyway)
                self.cpu_host.promo_stream(self.device).synchronize()
        if bsz < self.cpu_host.stream_min_rows:
            # Fused fast path: one kernel does the map translate + staging writes straight
            # into the pinned slot, skipping the whole activation payload (and, downstream,
            # the worker compute and the readback) when no CPU expert was selected. Replaces
            # three cudaMemcpyAsync launches, the int32 cast and the pad per layer per step
            if _split_fused:
                call = lambda: self.cpu_host.submit_issue_fused(
                    self.cpu_layer_idx, y, selected_experts, routing_weights,
                    self._split_map,
                    self._split_hist if self._split_map is not None else None,
                    self.cpu_split_first)
                pending = _sprof_wrap("issue", self.cpu_layer_idx, call) \
                    if _split_prof else call()
                if pending is not None:
                    return None, ("fused", pending)
            sel_cpu = self._split_translate(selected_experts)
            return None, self.cpu_host.submit_issue(
                self.cpu_layer_idx, y, sel_cpu, routing_weights)
        # Prefill chunks translate through the placement map without incrementing _split_hist so
        # multi-thousand-token prompts never drown out decode routing frequencies
        sel_cpu = self._split_translate(selected_experts, count_hist = False)
        # Single unified histogram over all physical slots [0..first+E_cpu) so both the GPU-resident
        # path and the streamed CPU path share one host sync instead of two. Under dynamic placement,
        # _split_translate has already rewritten selected_experts to physical slot ids in place
        # (including any spare promote-on-miss slots: total_bins == num_experts + _split_spares).
        overlap_opt = os.environ.get("EXL3_MOE_PREFILL_OVERLAP", "1") != "0"
        pre_cpu_counts = None
        self._split_prefill_gpu_counts = None
        spec = self.cpu_host.specs[self.cpu_layer_idx]
        stream_eligible = (
            spec.get("expert_bytes") is not None
            and spec["expert_bytes"] <= self.cpu_host.wslot_size
            and self.cpu_layer_idx in self.cpu_host.aux
        )
        if overlap_opt and stream_eligible and self.routing_first == 0 and self.num_local_experts == self.cpu_split_first:
            E_cpu = spec["num_experts"]
            total_bins = self.cpu_split_first + E_cpu
            if total_bins == self.num_experts + self._split_spares:
                all_flat = selected_experts.reshape(-1)
                all_counts1 = torch.zeros(total_bins + 1, dtype = torch.long, device = all_flat.device)
                all_counts1.scatter_add_(0, all_flat + 1, torch.ones_like(all_flat))
                all_h = all_counts1.tolist()
                gpu_list = all_h[1 : 1 + self.cpu_split_first]
                cpu_list = all_h[1 + self.cpu_split_first : 1 + total_bins]
                gpu_sent = all_h[0] + sum(cpu_list)
                cpu_neg = all_h[0] + sum(gpu_list)
                self._split_prefill_gpu_counts = gpu_list + [gpu_sent]
                pre_cpu_counts = (cpu_neg, cpu_list)
        partial, pending = self.cpu_host.begin_prefill(
            self.cpu_layer_idx, y, sel_cpu, routing_weights,
            precomputed_counts = pre_cpu_counts, defer_compute = overlap_opt)
        if pending is not None:
            return None, ("streamed_prefill", pending)
        return partial, None

    def _split_translate(self, selected_experts, count_hist = True):
        """Copy-path selection translate: dynamic placement runs the map kernel (optional hit counts,
        in-place physical-slot translate -- the bsz-1 routing statics are read by captured
        graphs at baked addresses -- and the worker-side selection with -1 sentinels for
        GPU-resident picks); the static split is a tail offset."""
        if self._split_map is None:
            return (selected_experts - self.cpu_split_first).clamp_min(-1)
        n = selected_experts.numel()
        if n <= 2048:
            buf = self._split_selcpu_t
            if buf is None or buf.numel() < n:
                buf = self._split_selcpu_t = torch.empty(
                    max(n, 64), dtype = torch.long, device = selected_experts.device)
            buf = buf[:n]
        else:
            # Prefill-sized selections stay transient so 40+ layers don't pin multi-MB buffers
            buf = torch.empty(n, dtype = torch.long, device = selected_experts.device)
        sel_cpu = buf.view(selected_experts.shape)
        ext.moe_split_map(
            selected_experts.view(-1), self._split_map,
            self._split_hist if count_hist else None,
            buf, self.cpu_split_first)
        return sel_cpu

    def cpu_offload_issue(self, shape, y, selected_experts, routing_weights, params):
        """Whole-layer offload: the routed sum (of the given shape) comes entirely from the
        worker. Returns (final_hidden_states, cpu_pending) like cpu_split_submit: decode-size
        batches are issued only, and cpu_split_combine collects them, so GPU work the caller
        enqueues in between (the shared expert) runs while the worker computes instead of
        behind the flag wait. Prefill-size batches take the streamed path, which overlaps
        internally. The autosplit measuring forward only observes VRAM allocation, which the
        CPU compute cannot affect, so it skips the (slow, full-chunk) host pass and just
        allocates the output."""
        if params.get("autosplit_measure"):
            return torch.zeros_like(y, dtype = torch.float).reshape(shape), None
        if y.shape[0] < self.cpu_host.stream_min_rows:
            return None, self.cpu_host.submit_issue(
                self.cpu_layer_idx, y, selected_experts, routing_weights)
        return self.cpu_host.submit_prefill(
            self.cpu_layer_idx, y, selected_experts, routing_weights
        ).reshape(shape), None

    def cpu_offload_forward(self, shape, y, selected_experts, routing_weights, params):
        """Single-phase form of cpu_offload_issue (issue and collect back to back)"""
        final_hidden_states, cpu_pending = self.cpu_offload_issue(shape, y, selected_experts, routing_weights, params)
        return self.cpu_split_combine(final_hidden_states, None, cpu_pending, shape)

    def cpu_split_combine(self, final_hidden_states, cpu_partial, cpu_pending, shape, fhs_ext = None):
        """Fold the CPU tail partial into the routed sum (stream-ordered: the collect
        enqueues a flag wait ahead of the readback, so the add consumes the worker's output
        exactly when it is ready). Fused handles add in place straight from the pinned slot
        (or skip the readback entirely for a job with no CPU-resident picks)."""
        if cpu_pending is not None:
            if isinstance(cpu_pending, tuple) and cpu_pending[0] == "streamed_prefill":
                if fhs_ext is not None and final_hidden_states is not None:
                    self.cpu_host.finish_prefill(cpu_pending[1], out_ext = fhs_ext)
                    return final_hidden_states
                cpu_partial = self.cpu_host.finish_prefill(cpu_pending[1])
            elif isinstance(cpu_pending, tuple) and cpu_pending[0] == "fused":
                f2 = final_hidden_states.view(-1, final_hidden_states.shape[-1])
                if _split_prof:
                    _sprof_wrap("wait", self.cpu_layer_idx,
                                lambda: self.cpu_host.submit_collect_fused(cpu_pending[1], f2))
                else:
                    self.cpu_host.submit_collect_fused(cpu_pending[1], f2)
                return final_hidden_states
            else:
                cpu_partial = self.cpu_host.submit_collect(cpu_pending)
        if cpu_partial is not None:
            # Whole-layer offload: the worker's output is the routed sum
            if final_hidden_states is None:
                final_hidden_states = cpu_partial.view(shape)
            elif fhs_ext is not None:
                final_hidden_states += cpu_partial.view(shape)
            else:
                final_hidden_states = final_hidden_states + cpu_partial.view(shape)
        return final_hidden_states

    def cpu_split_permuted(self) -> bool:
        """True when the split's expert lists were permuted hot-to-cold (a saved profile or an
        EXL3_MOE_CPU_SPLIT_STATS file). cpu_post_load then permutes the router tensors right
        after they load, so those must be filled eagerly even inside a deferred-load bracket;
        the rest of the module (every GPU-resident expert) keeps the batched deferred fill"""
        return self.cpu_split_first is not None and getattr(self, "_split_perm", None) is not None

    def load_cpu_offload(self, device: torch.Device, **kwargs) -> bool:
        """
        Experimental CPU expert offload: register the layer with the persistent CPU MoE worker
        (which loads the expert weights itself, concurrently with GPU loading) and load
        everything else (router, norms, shared experts) on the GPU as usual. Eligibility here
        uses header metadata only; the parent never fetches expert data. Returns False without
        side effects when the layer is ineligible (non-mul1 codebook, unsupported K, or mixed per-expert
        biases), in which case the caller falls back to the normal path.
        """
        stc = self.config.stc
        cpu = torch.device("cpu")
        experts = self.gates + self.ups + self.downs

        # Eligibility probe on the first expert of each projection before fetching bulk data
        probe = ([self.gates[0]] if self.gated else []) + [self.ups[0], self.downs[0]]
        for l in probe:
            if stc.get_tensor(l.key + ".mul1", cpu, optional = True) is None:
                print(f" !! {self.key}: experts are not mul1, CPU offload skipped")
                return False

        def hdr_shape(l):
            return stc.list_tensors(l.key)[l.key + ".trellis"]["shape"]
        for l in probe:
            if trellis_rate(hdr_shape(l)[-1]) is None:
                print(f" !! {self.key}: unsupported bitrate, CPU offload skipped")
                return False
        def bias_keys(ls):
            has = [(l.key + ".bias") in stc.tensor_file_map for l in ls]
            if any(has) and not all(has):
                print(f" !! {self.key}: mixed expert biases, CPU offload skipped")
                return None
            return all(has)
        checks = [bias_keys(ls) for ls in ([self.gates] if self.gated else []) + [self.ups, self.downs]]
        if any(c is None for c in checks):
            return False

        self.device = torch.device(device)
        self._load_tid2eid()
        expert_set = set(experts)
        for module in self.modules:
            if module not in expert_set:
                module.load(device, **kwargs)
        if self.e_score_correction_bias_key:
            for k in [self.e_score_correction_bias_key, "gate.e_score_correction_bias"]:
                # Loaded in its checkpoint precision: GLM-5.2's bias sits near 34.0 where
                # fp16 resolution (0.03) would swamp the inter-expert sigmoid score gaps. The
                # kernels get a centered fp16 copy (see RoutingCFG.e_score_bias_h)
                # no_defer: the fp32 working copy below is derived at load time, which a
                # deferred (unfilled) tensor would corrupt
                esb = self.config.stc.get_tensor(
                    f"{self.key}.{k}", self.device, optional = True, allow_bf16 = True,
                    no_defer = True)
                if esb is not None:
                    self.e_score_correction_bias = esb if esb.dtype == torch.half else esb.float()
                    break
        if self.per_expert_scale_key:
            self.per_expert_scale = self.config.stc.get_tensor(
                f"{self.key}.{self.per_expert_scale_key}", self.device, optional = True, allow_bf16 = True,
                no_defer = True)
        if self.e_score_bias_vl_key:
            esb_vl = self.config.stc.get_tensor(
                f"{self.key}.{self.e_score_bias_vl_key}", self.device, optional = True, allow_bf16 = True,
                no_defer = True)
            self.e_score_bias_vl = esb_vl.float() if esb_vl is not None else None
        self.load_routing(**kwargs)

        from ..model.moe_cpu_host import MoeCpuHost
        # One worker per component: an MTP head shares the config but loads after the main
        # model's worker has started, so it gets its own child (which loads only its own
        # layers from the same checkpoint)
        comp = getattr(self.config.infer_params, "moe_cpu_component", "text")
        host = MoeCpuHost.for_config(self.config)
        self.cpu_host = host
        self.cpu_component = comp
        def dims_of(l):
            s = stc.list_tensors(l.key)[l.key + ".trellis"]["shape"]
            return (s[0] * 16, s[1] * 16, trellis_rate(s[2]))
        gd = dims_of(self.gates[0]) if self.gated else None
        ud = dims_of(self.ups[0])
        dd = dims_of(self.downs[0])
        hi, ho = ud[0], dd[1]
        interm = ud[1]
        if host.num_workers > 1 and (interm % 128 != 0 or interm < 128 * host.num_workers):
            print(f" !! {self.key}: intermediate_size {interm} incompatible with {host.num_workers}-worker NUMA N-split, CPU offload skipped")
            return False

        # Small per-expert tensors resident on the GPU for the streamed-prefill dequant path
        # (lists, not stacks: the fetches may be deferred and fill in place)
        def fetch_aux(ls, suffix, optional = False):
            out = [stc.get_tensor(l.key + suffix, self.device, optional = optional,
                                  float2half = True) for l in ls]
            return out if not optional or out[0] is not None else None
        aux = dict(
            suh_u = fetch_aux(self.ups, ".suh"), svh_u = fetch_aux(self.ups, ".svh"),
            suh_d = fetch_aux(self.downs, ".suh"), svh_d = fetch_aux(self.downs, ".svh"),
            bias_u = fetch_aux(self.ups, ".bias", True),
            bias_d = fetch_aux(self.downs, ".bias", True),
        )
        if self.gated:
            aux["suh_g"] = fetch_aux(self.gates, ".suh")
            aux["svh_g"] = fetch_aux(self.gates, ".svh")
            aux["bias_g"] = fetch_aux(self.gates, ".bias", True)

        self.cpu_layer_idx = host.register_layer(
            self.key,
            [l.key for l in self.gates] if self.gated else [],
            [l.key for l in self.ups],
            [l.key for l in self.downs],
            self.activation_fn_idx,
            float(self.act_limit or 0.0),
            hi, ho, self.num_experts_per_tok,
            proj_dims = dict(g = gd, u = ud, d = dd),
            aux = aux,
            interm_fp32 = self.interm_dtype == torch.float,
            act_limit2 = float(self.act_limit2 or 0.0),
        )
        self.cpu_offload = True
        print(f" -- CPU-offloaded experts (worker): {self.key}")
        return True


    def load_cpu_split(self, device: torch.Device, split_k: int, **kwargs) -> bool:
        """
        Experimental per-layer expert split: register the TAIL split_k experts with the CPU MoE
        worker and shrink this module to a GPU-resident [0, E - split_k) slice (the existing
        expert-interval machinery masks the tail out of every GPU path, exactly like a TP
        expert shard). forward() then submits the tail partial to the worker right after
        routing and adds it to the GPU partial, so the CPU GEMMs overlap the layer's own GPU
        expert compute instead of serializing a whole layer. Registration only. The caller
        proceeds with the normal load, which now loads just the GPU slice.
        """
        stc = self.config.stc
        cpu = torch.device("cpu")
        first = self.num_experts - split_k

        # Same eligibility probes as the whole-layer path, on the tail experts
        probe = ([self.gates[first]] if self.gated else []) + [self.ups[first], self.downs[first]]
        for l in probe:
            if stc.get_tensor(l.key + ".mul1", cpu, optional = True) is None:
                print(f" !! {self.key}: experts are not mul1, CPU split skipped")
                return False
        def hdr_shape(l):
            return stc.list_tensors(l.key)[l.key + ".trellis"]["shape"]
        for l in probe:
            if trellis_rate(hdr_shape(l)[-1]) is None:
                print(f" !! {self.key}: unsupported bitrate, CPU split skipped")
                return False
        def bias_keys(ls):
            has = [(l.key + ".bias") in stc.tensor_file_map for l in ls[first:]]
            if any(has) and not all(has):
                print(f" !! {self.key}: mixed expert biases, CPU split skipped")
                return None
            return all(has)
        checks = [bias_keys(ls) for ls in ([self.gates] if self.gated else []) + [self.ups, self.downs]]
        if any(c is None for c in checks):
            return False

        # Optional frequency-guided placement (EXL3_MOE_CPU_SPLIT_STATS = json of per-layer
        # selection counts, e.g. from a probe run): permute the expert order hot-to-cold so
        # the offloaded tail holds the least-selected experts. The router weight rows (and
        # per-expert routing tensors) are permuted to match after they load, so selection
        # indices, GPU pointer tables and the worker's key list all live in the same permuted
        # space. Measured on lfm2.5: the coldest 12/32 experts draw ~8% of selections vs
        # 37.5% uniform, cutting the CPU share per layer ~4.5x
        self._split_perm = None
        self._split_profile = None
        self._split_seeded = False
        self._split_saved_lists = (self.gates, self.ups, self.downs)
        # Dynamic placement (default; EXL3_MOE_CPU_SWAP=0 disables): both the GPU's E - k
        # slots and the worker's k slots hold a CHANGING set of experts; a per-layer
        # router->slot map applied right after routing decides placement. A swap re-reads
        # both experts from the checkpoint: the promoted one into the GPU slot tensors in
        # place (all baked pointers stay valid), the demoted one into the worker's arena
        # via the install message (the child re-reads it from its own checkpoint handle)
        self._split_dynamic = os.environ.get("EXL3_MOE_CPU_SWAP", "1") != "0" \
            and not self.tid2eid_key
        # Promote-on-miss (EXL3_MOE_CPU_PROMOTE = spare slots per layer, default 4, 0 off): with
        # the pinned arena the parent moves experts between the GPU slots and the worker's arena
        # by DMA, so a routed expert the CPU had to compute can take a spare GPU slot for the
        # next tokens and the least-used resident goes the other way. The worker is registered
        # from `spares` experts below the GPU slice, whose GPU slots start out as the free
        # spares (their experts live in the worker's extra slots). At least one GPU slot stays a
        # regular resident: a promotion must beat the least-used resident's count, so a layer
        # whose slots all start empty would have nothing to beat and never promote
        spares = 0
        if self._split_dynamic and getattr(self.config.infer_params, "moe_cpu_pinned_arena", False):
            spares = max(0, int(os.environ.get("EXL3_MOE_CPU_PROMOTE", 4)))
        spares = min(spares, max(0, first - 1))
        self._split_spares = spares
        wfirst = first - spares
        # Hot/cold placement: an explicit stats file (EXL3_MOE_CPU_SPLIT_STATS) or, failing
        # that, the profile a previous run of this model saved (save_expert_stats). The expert
        # lists are permuted hottest first, so the GPU slice holds the frequent experts from
        # the first token and the worker the rare ones; the dynamic map then starts from there
        counts = None
        if not self.tid2eid_key:
            stats_path = os.environ.get("EXL3_MOE_CPU_SPLIT_STATS")
            if stats_path:
                import json
                counts = json.load(open(stats_path)).get(self.key)
                if counts is None:
                    print(f" !! {self.key}: no routing stats for layer, tail placement unpermuted")
            else:
                counts = _expert_stats_load(self.config, self.num_experts).get(self.key)
        if counts is not None and len(counts) == self.num_experts:
            perm = sorted(range(self.num_experts), key = lambda e: -counts[e])
            self._split_perm = perm
            self._split_profile = [float(counts[e]) for e in perm]
            if self.gated:
                self.gates = [self.gates[e] for e in perm]
            self.ups = [self.ups[e] for e in perm]
            self.downs = [self.downs[e] for e in perm]
            self._split_seeded = True

        self.device = torch.device(device)

        from ..model.moe_cpu_host import MoeCpuHost
        comp = getattr(self.config.infer_params, "moe_cpu_component", "text")
        host = MoeCpuHost.for_config(self.config)
        self.cpu_host = host
        self.cpu_component = comp

        def dims_of(l):
            s = stc.list_tensors(l.key)[l.key + ".trellis"]["shape"]
            return (s[0] * 16, s[1] * 16, trellis_rate(s[2]))
        gd = dims_of(self.gates[first]) if self.gated else None
        ud = dims_of(self.ups[first])
        dd = dims_of(self.downs[first])
        hi, ho = ud[0], dd[1]
        interm = ud[1]
        if host.num_workers > 1 and (interm % 128 != 0 or interm < 128 * host.num_workers):
            print(f" !! {self.key}: intermediate_size {interm} incompatible with {host.num_workers}-worker NUMA N-split, CPU split skipped")
            return False

        def fetch_aux(ls, suffix, optional = False):
            out = [stc.get_tensor(l.key + suffix, self.device, optional = optional,
                                  float2half = True) for l in ls[wfirst:]]
            return out if not optional or out[0] is not None else None
        aux = dict(
            suh_u = fetch_aux(self.ups, ".suh"), svh_u = fetch_aux(self.ups, ".svh"),
            suh_d = fetch_aux(self.downs, ".suh"), svh_d = fetch_aux(self.downs, ".svh"),
            bias_u = fetch_aux(self.ups, ".bias", True),
            bias_d = fetch_aux(self.downs, ".bias", True),
        )
        if self.gated:
            aux["suh_g"] = fetch_aux(self.gates, ".suh")
            aux["svh_g"] = fetch_aux(self.gates, ".svh")
            aux["bias_g"] = fetch_aux(self.gates, ".bias", True)

        self.cpu_layer_idx = host.register_layer(
            self.key,
            [l.key for l in self.gates[wfirst:]] if self.gated else [],
            [l.key for l in self.ups[wfirst:]],
            [l.key for l in self.downs[wfirst:]],
            self.activation_fn_idx,
            float(self.act_limit or 0.0),
            hi, ho, self.num_experts_per_tok,
            proj_dims = dict(g = gd, u = ud, d = dd),
            aux = aux,
            interm_fp32 = self.interm_dtype == torch.float,
            act_limit2 = float(self.act_limit2 or 0.0),
        )

        self._split_wfirst = wfirst
        # Shrink to the GPU slice. The tail Linears leave the module tree entirely (never
        # loaded); unload() restores them so a reload can redo the split cleanly
        tail = set((self.gates[first:] if self.gated else []) + self.ups[first:] + self.downs[first:])
        self._split_saved = (*self._split_saved_lists, self.modules,
                            self.num_local_experts, self.routing_first, self.routing_last)
        del self._split_saved_lists
        self.gates = self.gates[:first] if self.gated else self.gates
        self.ups = self.ups[:first]
        self.downs = self.downs[:first]
        self.modules = [m for m in self.modules if m not in tail]
        self.num_local_experts = first
        self.routing_first = 0
        self.routing_last = first
        self.cpu_split_first = first
        mode = ("promote-on-miss" if spares else "dynamic") if self._split_dynamic else "static"
        print(f" -- CPU split experts (worker, {mode}): {self.key} "
              f"[{first}..{self.num_experts}) of {self.num_experts}"
              + (f", {spares} spare slots" if spares else "")
              + (", placement from saved profile" if getattr(self, "_split_seeded", False) else ""))
        return True


    def _split_swap_tick(self):
        """Dynamic placement sweep trigger: the first registered module counts decode
        steps; every EXL3_MOE_CPU_SWAP_INTERVAL steps, quiesce (one full synchronize,
        every issued worker job's collect is already enqueued, so after the sync the ring is
        drained and the child idle) and let each split layer promote its hottest CPU experts
        into the slots of its coldest GPU experts."""
        ip = self.config.infer_params
        reg = ip.moe_cpu_swap_modules
        if reg[0] is not self:
            return
        is_prefill = self._split_submit_rows >= self.cpu_host.stream_min_rows
        if not is_prefill:
            self._swap_tick_count += 1
            self._split_step_count += 1
            if self._split_step_count % _STATS_SAVE_INTERVAL == 0:
                save_expert_stats(ip)
        if self._split_spares:
            # Promote-on-miss replaces the sweep: the landed transfers take effect ahead of this pass's translates,
            # and the pass is decided once its launches are queued (promote_tick)
            promote_tick(ip)
            ps = _split_promote_land(ip, reg)
            ps.decide_rows = self._split_submit_rows
            return
        if is_prefill:
            return
        interval = int(os.environ.get("EXL3_MOE_CPU_SWAP_INTERVAL", 128))
        if self._swap_tick_count < interval:
            return
        # A placement change is a small numeric step for every touched expert (the same
        # weights compute slightly differently on the two devices), so sweeping mid-stream
        # visibly derails a generation in progress. Mark the sweep pending and let the
        # generator run it from its queue-drained hook; fall back to sweeping inline only
        # when badly overdue (raw model.forward drivers with no generator, e.g. perf.py)
        ip.moe_cpu_swap_pending = True
        if self._swap_tick_count < 4 * interval:
            return
        run_pending_swap_sweeps(ip)

    def _split_sweep_layer_reset(self):
        self._swap_tick_count = 0

    def _split_sweep_candidates(self):
        """Swaps worth making in this layer, as (hits gained, cold expert, hot expert): the hottest
        CPU-resident expert against the coldest GPU-resident one and so on, while the pair clears the
        hysteresis ratio, the floor and the noise margin. Experts are ranked by their share of the
        long-run hits mixed with their share of the recent ones, in units of recent hits."""
        first = self.cpu_split_first
        hyst = float(os.environ.get("EXL3_MOE_CPU_SWAP_HYST", 1.2))
        mp = self._split_map.tolist()
        recent = self._split_hist.to("cpu", copy = True)
        self._split_long = self._split_long * _LONG_DECAY + (recent - self._split_folded)
        self._split_folded = recent
        total = float(recent.sum())
        if total <= 0.0:
            return []
        hist = (self._split_long * ((1.0 - _RECENT_WEIGHT) * total / float(self._split_long.sum()))
                + recent * _RECENT_WEIGHT).tolist()
        # Multiple of the uniform expectation an expert needs for a GPU slot
        floor = float(os.environ.get("EXL3_MOE_CPU_SWAP_FLOOR", 1.0)) * sum(hist) / self.num_experts
        head = sorted((hist[r], r) for r in range(self.num_experts) if mp[r] < first)
        tail = sorted(((hist[r], r) for r in range(self.num_experts) if mp[r] >= first), reverse = True)
        out = []
        for (c_cold, r_cold), (c_hot, r_hot) in zip(head, tail):
            # With short accumulation windows the counts are only a few hits, and 5 against 1 clears any
            # ratio: without a margin of three standard deviations of the difference the sweep would churn
            # on noise forever (each churn a checkpoint read)
            if c_hot < max(hyst * c_cold, floor) or c_hot - c_cold < 3.0 * (c_hot + c_cold) ** 0.5:
                break
            out.append((c_hot - c_cold, r_cold, r_hot))
        return out

    def _split_sweep_layer(self, swaps):
        """One placement sweep for this layer: make the given (cold expert, hot expert) swaps.
        The promoted expert's tensors are re-read from the checkpoint
        into the demoted expert's slot IN PLACE, so every baked pointer (multilinear tables,
        captured graphs, fused stacks) stays valid; the demoted expert becomes CPU-resident
        by map update alone, since the worker holds every expert. Skips shape-mismatched
        pairs (per-expert quant width differences). Decays the counts afterwards so the
        stats track recent routing."""
        mp = self._split_map.cpu()
        nswaps = 0
        for r_cold, r_hot in swaps:
            if self._split_swap_experts(r_cold, r_hot, mp):
                nswaps += 1
        if nswaps:
            if os.environ.get("EXL3_MOE_CPU_SWAP_VERIFY"):
                assert mp.sort().values.equal(torch.arange(self.num_experts)), \
                    f"{self.key}: placement map is not a permutation after sweep"
            self._split_map.copy_(mp.to(self._split_map.device))
        self._split_hist.mul_(0.5)
        self._split_folded = self._split_folded * 0.5
        return nswaps

    def _split_swap_experts(self, r_cold, r_hot, mp):
        """Promote router expert r_hot into the GPU slot of r_cold (checkpoint read +
        in-place tensor copy), demote r_cold by map update. mp is the host-side map, updated
        on success."""
        stc = self.config.stc
        slot = int(mp[r_cold])
        full_g, full_u, full_d = self._split_saved_lists_ref()
        proj = ([(full_g, self.gates)] if self.gated else []) \
            + [(full_u, self.ups), (full_d, self.downs)]
        pairs = []
        for full, cur in proj:
            src_key = full[r_hot].key
            dst = cur[slot].inner
            shp = stc.list_tensors(src_key)[src_key + ".trellis"]["shape"]
            if list(shp) != list(dst.trellis.shape):
                return False
            pairs.append((src_key, dst))
        # The demoted expert also must match the worker slot's tenant (= the promoted
        # expert's shapes, since they exchange homes) for the in-place arena copy
        for full, _ in proj:
            k_cold = full[r_cold].key
            k_hot = full[r_hot].key
            sc = stc.list_tensors(k_cold)[k_cold + ".trellis"]["shape"]
            sh = stc.list_tensors(k_hot)[k_hot + ".trellis"]["shape"]
            if list(sc) != list(sh):
                return False

        for src_key, dst in pairs:
            dst.trellis.copy_(stc.get_tensor(src_key + ".trellis", dst.trellis.device))
            dst.suh.copy_(stc.get_tensor(src_key + ".suh", dst.suh.device, float2half = True))
            dst.svh.copy_(stc.get_tensor(src_key + ".svh", dst.svh.device, float2half = True))
            if getattr(dst, "bias", None) is not None:
                b = stc.get_tensor(src_key + ".bias", dst.bias.device, optional = True,
                                   float2half = True)
                if b is not None:
                    dst.bias.copy_(b)

        # Demote r_cold into the worker slot r_hot vacated: the child re-reads the weights
        # from its own checkpoint handle into the arena in place (we are quiesced), and the
        # streamed-prefill aux copies for that slot update to match
        cpu_local = int(mp[r_hot]) - self.cpu_split_first
        keys = ([full_g[r_cold].key] if self.gated else []) \
            + [full_u[r_cold].key, full_d[r_cold].key]
        self.cpu_host.install_expert(self.cpu_layer_idx, cpu_local, keys)
        aux = self.cpu_host.aux.get(self.cpu_layer_idx)
        if aux:
            names = ([("suh_g", full_g), ("svh_g", full_g), ("bias_g", full_g)] if self.gated else []) \
                + [("suh_u", full_u), ("svh_u", full_u), ("bias_u", full_u),
                   ("suh_d", full_d), ("svh_d", full_d), ("bias_d", full_d)]
            for name, full in names:
                lst = aux.get(name)
                if lst is None or lst[cpu_local] is None:
                    continue
                suffix = "." + name.split("_")[0]
                t = stc.get_tensor(full[r_cold].key + suffix, lst[cpu_local].device,
                                   optional = name.startswith("bias"), float2half = True)
                if t is not None:
                    lst[cpu_local].copy_(t)

        if os.environ.get("EXL3_MOE_CPU_SWAP_VERIFY"):
            # Read back the promoted slot and compare against the checkpoint (catches any
            # copy/stream/layout unfaithfulness in the real sweep context)
            torch.cuda.synchronize()
            for src_key, dst in pairs:
                for tname, live in (("trellis", dst.trellis), ("suh", dst.suh), ("svh", dst.svh)):
                    fresh = stc.get_tensor(src_key + "." + tname, live.device,
                                           float2half = tname != "trellis")
                    assert torch.equal(fresh, live), \
                        f"swap verify failed: {src_key}.{tname}"
        mp[r_cold], mp[r_hot] = int(mp[r_hot]), slot
        return True

    def _split_saved_lists_ref(self):
        """The full expert Linear lists (GPU slice and worker tail together) in ROUTER order. The
        saved lists are in checkpoint order; with a hot/cold placement permutation in effect, router
        id r is checkpoint expert _split_perm[r] (the router tensors were permuted the same way at
        load), so the sweep's checkpoint reads, the demotion's install keys and the transfer verify
        must all go through the permutation."""
        g, u, d = self._split_saved[0], self._split_saved[1], self._split_saved[2]
        perm = self._split_perm
        if perm is not None:
            g = [g[e] for e in perm] if self.gated else g
            u = [u[e] for e in perm]
            d = [d[e] for e in perm]
        return g, u, d
