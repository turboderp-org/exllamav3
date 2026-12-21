"""Async CUDA-stream prefetching for offloaded ExLlamaV3 GatedMLP weights.

Replaces zero-copy mapped pinned reads (`GatedMLP.pin_linears()`, which stall SMs
on PCIe reads inside GEMM kernels) with:
  - Offloaded layers whose trellis weights are stored in page-locked host memory
    (`PinnedArena`, mapped=False) as one contiguous blob per slot.
  - A shared GPU staging buffer (1-slot single buffer, or 2-slot ping-pong ring
    for `down_proj` offloading so compute and H2D DMA overlap with zero PCIe
    bubbles) whose device pointers never move, so `MultiLinear` and `BC_GatedMLP`
    CUDA graphs continue to work untouched at full GDDR7 speed.
  - A dedicated H2D `torch.cuda.Stream` synchronized via per-buffer
    `torch.cuda.Event`s (`ready_events` / `done_events`).

Use `install_async_mlp_loader(...)` *before* `model.load(...)` so offloaded
trellises are evacuated to pinned host memory immediately as each layer loads
(avoiding any peak-VRAM spike during startup).
"""

from __future__ import annotations

import gc
import math
import types
from dataclasses import dataclass

import torch

from exllamav3.cache.cache import alloc_sysmem_views
from exllamav3.cache.quant import CacheLayer_quant
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.mlp import GatedMLP
from exllamav3.modules.quant.exl3 import LinearEXL3
from exllamav3.modules.transformer import TransformerBlock
from exllamav3.util.memory import gc_paused
from exllamav3.util.pinned_arena import PinnedArena
from exllamav3.util.tensor import g_tensor_cache

_ALIGN = 4096


def _align_up(n: int, align: int = _ALIGN) -> int:
    return (n + align - 1) // align * align


def _select_spaced_indices(num_layers: int, count: int) -> list[int]:
    """Choose `count` evenly spaced indices in `[1, num_layers - 2]`.

    Avoids index 0 (gives wrap-around prefetch from the previous step headroom
    in single-buffer mode) and index `num_layers - 1` (skipped on prefill chunks
    by `TransformerBlock.forward`).
    """
    if count <= 0:
        return []
    usable_start = 1 if num_layers > 2 else 0
    usable_end = (num_layers - 2) if num_layers > 2 else (num_layers - 1)
    span = usable_end - usable_start + 1
    if count > span:
        usable_start = 0
        usable_end = num_layers - 1
        span = num_layers
    if count > span:
        raise ValueError(f"Requested {count} offloaded layers, only {span} available")
    if count == 1:
        return [usable_start + span // 2]
    tail_margin = min(7, max(0, span // (count + 2)))
    eff_end = max(usable_start + count - 1, usable_end - tail_margin)
    step = (eff_end - usable_start) / (count - 1)
    idxs = [usable_start + int(round(i * step)) for i in range(count)]
    out: list[int] = []
    for idx in idxs:
        idx = max(usable_start, min(usable_end, idx))
        if out and idx <= out[-1]:
            idx = out[-1] + 1
        out.append(idx)
    return out


def _select_spaced_from_pool(pool: list[int], count: int) -> list[int]:
    """Pick `count` evenly spaced entries from sorted `pool`, anchoring both ends.

    Anchoring the first and last eligible layers (e.g. L0 and L50) minimizes the
    serial wrap-around window outside the ping-pong streaming loop.
    """
    n = len(pool)
    if count <= 0 or n == 0:
        return []
    if count >= n:
        return list(pool)
    if count == 1:
        return [pool[n // 2]]
    step = (n - 1) / (count - 1)
    out: list[int] = []
    prev_pos = -1
    for i in range(count):
        pos = int(round(i * step))
        pos = max(prev_pos + 1, min(n - (count - i), pos))
        out.append(pool[pos])
        prev_pos = pos
    return out


@dataclass
class _OffloadedSlot:
    slot_idx: int
    layer_idx: int
    buf_idx: int
    mlp: GatedMLP
    arena: PinnedArena
    host_blob: torch.Tensor  # uint8 pinned host tensor of length `blob_bytes`
    blob_bytes: int
    orig_forward: object


class AsyncMLPPrefetcher:
    """Manages a 1-slot or 2-slot ping-pong GPU staging buffer and async H2D prefetch."""

    def __init__(
        self,
        device: torch.device,
        stage_blob: torch.Tensor,
        slot_cap_bytes: int,
        num_buffers: int,
        slots: list[_OffloadedSlot],
        mode: str,
        net_saved_bytes: int,
    ):
        self.device = device
        self.stage_blob = stage_blob
        self.slot_cap_bytes = slot_cap_bytes
        self.num_buffers = num_buffers
        self.slots = slots
        self.mode = mode
        self.net_saved_bytes = net_saved_bytes
        self.copy_stream = torch.cuda.Stream(device=device)
        self.ready_events = [torch.cuda.Event() for _ in range(num_buffers)]
        self.done_events = [torch.cuda.Event() for _ in range(num_buffers)]
        self.staged_slot: list[int] = [-1] * num_buffers

        for b in range(min(num_buffers, len(self.slots))):
            self._stage_sync(b, b)

    @property
    def layer_indices(self) -> list[int]:
        return [s.layer_idx for s in self.slots]

    def _stage_sync(self, slot_idx: int, buf: int):
        slot = self.slots[slot_idx]
        base = buf * self.slot_cap_bytes
        self.stage_blob[base : base + slot.blob_bytes].copy_(slot.host_blob, non_blocking=False)
        self.ready_events[buf].record(torch.cuda.current_stream(self.device))
        self.staged_slot[buf] = slot_idx

    def _enqueue_prefetch(self, slot_idx: int, buf: int, compute_stream: torch.cuda.Stream):
        slot = self.slots[slot_idx]
        self.done_events[buf].record(compute_stream)
        self.copy_stream.wait_event(self.done_events[buf])
        base = buf * self.slot_cap_bytes
        with torch.cuda.stream(self.copy_stream):
            self.stage_blob[base : base + slot.blob_bytes].copy_(slot.host_blob, non_blocking=True)
            self.ready_events[buf].record(self.copy_stream)
        self.staged_slot[buf] = slot_idx

    def run_slot(self, slot_idx: int, x: torch.Tensor, params: dict, out_dtype=None):
        slot = self.slots[slot_idx]
        nb = self.num_buffers
        buf = slot.buf_idx
        compute_stream = torch.cuda.current_stream(self.device)

        if self.staged_slot[buf] != slot_idx:
            self._enqueue_prefetch(slot_idx, buf, compute_stream)

        compute_stream.wait_event(self.ready_events[buf])
        out = slot.orig_forward(x, params, out_dtype)

        n = len(self.slots)
        if n > nb:
            nxt = slot_idx + nb
            if nxt >= n:
                # Wrap to the first slot bound to this buffer (`0` or `1`) so parity
                # matches even when `n` is odd.
                nxt = buf
            self._enqueue_prefetch(nxt, buf, compute_stream)
        return out

    def close(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        for s in self.slots:
            s.arena.close()
        self.slots.clear()
        self.stage_blob = None


def _target_linears(mlp: GatedMLP, mode: str):
    if mode == "mlp":
        return [mlp.gates[0], mlp.ups[0], mlp.downs[0]]
    return [mlp.downs[0]]


def _mlp_trellis_blob_bytes(stc, mlp_key: str, mode: str) -> int:
    """Compute aligned staging blob size in bytes for one GatedMLP from safetensors headers."""
    if stc is None or not mlp_key or not hasattr(stc, "tensor_file_map") or not hasattr(stc, "file_headers"):
        return 0
    suffixes = (".down_proj.trellis",) if mode == "down" else (".gate_proj.trellis", ".up_proj.trellis", ".down_proj.trellis")
    off = 0
    for suf in suffixes:
        k = mlp_key + suf
        fn = stc.tensor_file_map.get(k)
        if fn is None:
            continue
        hdr = stc.file_headers.get(fn, {}).get(k)
        if hdr and "data_offsets" in hdr:
            a, b = hdr["data_offsets"]
            off = _align_up(off + (b - a))
    return off


def _plan_down_ring(layer_down_bytes: list[int], deficit_b: float) -> tuple[list[int], int, int, int] | None:
    """Find the smallest-DMA ping-pong `down_proj` offload plan covering `deficit_b`.

    Avoids the final layer (skipped on intermediate prefill chunks) and tries
    ascending per-layer size caps first so rare larger bitrates do not inflate
    the shared staging buffers. Returns `(positions, num_buffers, stage_bytes,
    net_saved_bytes)` or `None` if `down_proj` offloading alone cannot cover
    `deficit_b`.
    """
    tb_count = len(layer_down_bytes)
    usable = [i for i in range(tb_count - 1) if layer_down_bytes[i] > 0]
    if len(usable) < 2:
        return None
    caps = sorted({layer_down_bytes[i] for i in usable})
    for cap in caps:
        pool = [i for i in usable if layer_down_bytes[i] <= cap]
        if len(pool) < 2:
            continue
        for count in range(2, len(pool) + 1):
            nb = 2 if count >= 4 else 1
            if count <= nb:
                continue
            chosen = _select_spaced_from_pool(pool, count)
            slot_cap = max(layer_down_bytes[i] for i in chosen)
            stage_b = nb * slot_cap
            net_saved = sum(layer_down_bytes[i] for i in chosen) - stage_b
            if net_saved >= deficit_b:
                return chosen, nb, stage_b, net_saved
    return None


def estimate_auto_async_mlp(
    model,
    cache=None,
    chunk_size: int = 1024,
    reserve_mib: int = 256,
    device: str | torch.device = "cuda:0",
    mode: str = "auto",
) -> tuple[int, dict]:
    """Choose the minimum async offload plan so the model + KV cache + prefill scratch
    stay cleanly above `reserve_mib` of free VRAM given current desktop/GPU usage.

    With `mode="auto"`, prefers a 2-slot ping-pong `down_proj` ring (smaller
    staging buffer, finer granularity, zero compute/PCIe bubble) and falls back
    to full-MLP offloading only if the deficit exceeds all `down_proj`s.

    Call right before `model.load(...)` (after draft model / draft cache are loaded).
    Returns `(net_offload, info_dict)`.
    """
    if mode not in ("auto", "mlp", "down"):
        raise ValueError(f"Unsupported async prefetch mode: {mode!r}")

    cuda_dev = torch.device(device)
    torch.cuda.empty_cache()
    free_b, total_b = torch.cuda.mem_get_info(cuda_dev)
    free_mib = free_b / (1024 * 1024)
    total_mib = total_b / (1024 * 1024)

    stc = getattr(model.config, "stc", None)
    weights_b = 0
    layer_mlp_bytes: list[int] = []
    layer_down_bytes: list[int] = []
    tb_count = 0

    if stc is not None and hasattr(stc, "tensor_file_map") and hasattr(stc, "file_headers"):
        def _collect_prefixes(mod, out: list[str]):
            k = getattr(mod, "key", None)
            if k:
                out.append(k)
            for sub in getattr(mod, "modules", ()):
                _collect_prefixes(sub, out)

        gpu_prefixes: list[str] = []
        mlp_keys: list[str] = []
        for mod in model.modules:
            if mod.caps.get("prefer_cpu"):
                continue
            _collect_prefixes(mod, gpu_prefixes)
            if isinstance(mod, TransformerBlock) and isinstance(mod.mlp, GatedMLP):
                tb_count += 1
                mlp_keys.append(getattr(mod.mlp, "key", "") or "")

        seen: set[str] = set()
        for k, fn in stc.tensor_file_map.items():
            if k in seen:
                continue
            for p in gpu_prefixes:
                if k == p or k.startswith(p + "."):
                    seen.add(k)
                    hdr = stc.file_headers.get(fn, {}).get(k)
                    if hdr and "data_offsets" in hdr:
                        a, b = hdr["data_offsets"]
                        weights_b += b - a
                    break

        layer_mlp_bytes = [_mlp_trellis_blob_bytes(stc, mk, "mlp") for mk in mlp_keys]
        layer_down_bytes = [_mlp_trellis_blob_bytes(stc, mk, "down") for mk in mlp_keys]
    else:
        tb_count = sum(
            1 for m in model.modules if isinstance(m, TransformerBlock) and isinstance(m.mlp, GatedMLP)
        )

    cache_b = 0
    if cache is not None and not getattr(cache, "initialized", False):
        for layer in getattr(cache, "layers", {}).values():
            cache_b += layer.storage_size() + (layer.overhead_size() if hasattr(layer, "overhead_size") else 0)
        for layer in getattr(cache, "recurrent_layers", {}).values():
            cache_b += layer.storage_size() + (layer.overhead_size() if hasattr(layer, "overhead_size") else 0)

    weights_mib = weights_b / (1024 * 1024)
    cache_mib = cache_b / (1024 * 1024)
    # Empirically calibrated on RTX 5070 12 GB (Muse 30B 262K):
    # CUDA graphs + PyTorch allocator overhead ~265 MiB, peak prefill scratch
    # (FP16 dequant temp + activations) ~290 + 0.32 * chunk_size MiB.
    load_overhead_mib = 265.0
    scratch_mib = 290.0 + 0.32 * max(128, int(chunk_size))
    needed_mib = weights_mib + cache_mib + load_overhead_mib + scratch_mib + float(reserve_mib)
    deficit_mib = needed_mib - free_mib

    chosen_mode = "down" if mode in ("auto", "down") else "mlp"
    chosen_positions: list[int] | None = None
    num_buffers = 1
    stage_mib = 0.0
    total_dma_mib = 0.0
    net_saved_mib = 0.0
    net_offload = 0

    max_offload = max(0, tb_count - 2)
    if deficit_mib <= 0 or max_offload == 0:
        net_offload = 0
    else:
        deficit_b = deficit_mib * 1024 * 1024
        if mode in ("auto", "down") and len(layer_down_bytes) == tb_count and all(b > 0 for b in layer_down_bytes):
            plan = _plan_down_ring(layer_down_bytes, deficit_b)
            if plan is not None:
                chosen_positions, num_buffers, stage_b, net_saved_b = plan
                chosen_mode = "down"
                net_offload = max(1, len(chosen_positions) - num_buffers)
                stage_mib = stage_b / (1024 * 1024)
                total_dma_mib = sum(layer_down_bytes[i] for i in chosen_positions) / (1024 * 1024)
                net_saved_mib = net_saved_b / (1024 * 1024)

        if chosen_positions is None:
            chosen_mode = "mlp"
            num_buffers = 1
            if len(layer_mlp_bytes) == tb_count and all(b > 0 for b in layer_mlp_bytes):
                net_offload = max_offload
                for cand in range(1, max_offload + 1):
                    chosen = _select_spaced_indices(tb_count, cand + 1)
                    chosen_sizes = [layer_mlp_bytes[p] for p in chosen]
                    slot_cap = max(chosen_sizes)
                    net_saved_b = sum(chosen_sizes) - slot_cap
                    if net_saved_b >= deficit_b:
                        net_offload = cand
                        chosen_positions = chosen
                        stage_mib = slot_cap / (1024 * 1024)
                        total_dma_mib = sum(chosen_sizes) / (1024 * 1024)
                        net_saved_mib = net_saved_b / (1024 * 1024)
                        break
            else:
                valid_b = [b for b in layer_mlp_bytes if b > 0]
                avg_mib = (sum(valid_b) / len(valid_b) / (1024 * 1024)) if valid_b else 158.0
                net_offload = min(max_offload, max(1, int(math.ceil(deficit_mib / avg_mib))))

    ref_bytes = layer_down_bytes if chosen_mode == "down" else layer_mlp_bytes
    valid_ref = [b for b in ref_bytes if b > 0]
    layer_mib = (sum(valid_ref) / len(valid_ref) / (1024 * 1024)) if valid_ref else 0.0

    info = {
        "free_before_mib": round(free_mib, 1),
        "total_mib": round(total_mib, 1),
        "weights_mib": round(weights_mib, 1),
        "cache_mib": round(cache_mib, 1),
        "scratch_mib": round(scratch_mib, 1),
        "reserve_mib": float(reserve_mib),
        "layer_mib": round(layer_mib, 1),
        "deficit_mib": round(deficit_mib, 1),
        "mode": chosen_mode,
        "num_buffers": num_buffers,
        "layer_positions": chosen_positions,
        "stage_mib": round(stage_mib, 1),
        "total_dma_mib": round(total_dma_mib, 1),
        "net_saved_mib": round(net_saved_mib, 1),
        "net_offload": net_offload,
    }
    return net_offload, info


def install_async_mlp_loader(
    model,
    net_offload: int,
    mode: str = "mlp",
    layer_positions: list[int] | None = None,
    num_buffers: int | None = None,
) -> dict:
    """Hook `model._load_single` to offload spaced GatedMLPs or `down_proj`s to
    pinned host memory during load with a 1-slot or 2-slot ping-pong GPU staging
    buffer and async CUDA-stream prefetching.

    Returns a state dict that will contain `"prefetcher"` (the `AsyncMLPPrefetcher`)
    once `model.load(...)` completes.
    """
    if mode not in ("mlp", "down"):
        raise ValueError(f"Unsupported async prefetch mode: {mode!r}")

    tb_mod_indices = [
        i for i, m in enumerate(model.modules)
        if isinstance(m, TransformerBlock) and isinstance(m.mlp, GatedMLP)
    ]
    if layer_positions is not None:
        chosen_pos = list(layer_positions)
    else:
        if net_offload <= 0:
            return {"prefetcher": None}
        nb_est = num_buffers if num_buffers is not None else (2 if (mode == "down" and net_offload >= 2) else 1)
        if mode == "down":
            usable = list(range(max(0, len(tb_mod_indices) - 1)))
            chosen_pos = _select_spaced_from_pool(usable, min(len(usable), net_offload + nb_est))
        else:
            chosen_pos = _select_spaced_indices(len(tb_mod_indices), net_offload + nb_est)

    if num_buffers is None:
        num_buffers = 2 if (mode == "down" and len(chosen_pos) >= 4) else 1
    num_buffers = max(1, min(2, int(num_buffers)))

    if len(chosen_pos) <= num_buffers and layer_positions is None:
        return {"prefetcher": None}

    offload_mod_order = [tb_mod_indices[p] for p in chosen_pos]
    offload_slot_by_mod = {mod_idx: slot_idx for slot_idx, mod_idx in enumerate(offload_mod_order)}

    state: dict = {
        "mode": mode,
        "num_buffers": num_buffers,
        "chosen_positions": chosen_pos,
        "prefetcher": None,
    }

    def _load_single_async(progressbar, device, cfg, modules, verbose, attached_modules=None):
        stage_blob: torch.Tensor | None = None
        slot_cap_bytes = 0
        stc = getattr(cfg, "stc", None)
        for mod_idx in offload_mod_order:
            mod = modules[mod_idx]
            mk = getattr(getattr(mod, "mlp", None), "key", "") or ""
            b = _mlp_trellis_blob_bytes(stc, mk, mode)
            if b > slot_cap_bytes:
                slot_cap_bytes = b

        slots: list[_OffloadedSlot] = []
        cuda_dev = torch.device(device)

        for idx, module in enumerate(modules):
            slot_idx = offload_slot_by_mod.get(idx)
            do_offload = slot_idx is not None
            defer = module.can_defer_load()
            with gc_paused():
                if defer:
                    cfg.stc.begin_deferred_load(arena=not do_offload)
                module.load(torch.device("cpu") if module.caps.get("prefer_cpu") else device)
                if defer:
                    cfg.stc.end_deferred_load()

            if do_offload:
                mlp: GatedMLP = module.mlp
                assert mlp.num_slices == 1, f"Async prefetch expects single-slice GatedMLP, got {mlp.num_slices}"
                lins = _target_linears(mlp, mode)

                layout: list[tuple[int, int, tuple[int, ...], torch.dtype]] = []
                off = 0
                for lin in lins:
                    assert isinstance(lin.inner, LinearEXL3), f"Expected LinearEXL3 for {lin.key}"
                    t = lin.inner.trellis
                    nb = t.numel() * t.element_size()
                    layout.append((off, nb, tuple(t.shape), t.dtype))
                    off = _align_up(off + nb)
                blob_bytes = off
                if slot_cap_bytes < blob_bytes:
                    assert stage_blob is None, (
                        f"Layer {module.layer_idx} blob ({blob_bytes} B) exceeds slot capacity ({slot_cap_bytes} B)"
                    )
                    slot_cap_bytes = blob_bytes

                with torch.cuda.device(cuda_dev):
                    arena = PinnedArena(
                        blob_bytes,
                        f"AsyncPrefetch {mode} layer {module.layer_idx}",
                        mapped=False,
                        required=True,
                    )
                host_blob = arena.tensor[:blob_bytes]

                for lin, (off, nb, shape, dtype) in zip(lins, layout):
                    assert isinstance(lin.inner, LinearEXL3), f"Expected LinearEXL3 for {lin.key}"
                    t = lin.inner.trellis
                    if not t.is_contiguous():
                        t = t.contiguous()
                    host_view = host_blob[off : off + nb].view(dtype).view(shape)
                    host_view.copy_(t, non_blocking=False)
                    lin.inner.trellis = None
                    lin.inner.bc = None

                # Release pre-offload MultiLinear / BC_GatedMLP before pointing at stage_views
                if mlp.bc is not None:
                    mlp.bc = None
                for s_i in range(mlp.num_slices):
                    if mlp.multi_gu[s_i] is not None:
                        mlp.multi_gu[s_i].unload()
                        mlp.multi_gu[s_i] = None

                if stage_blob is None:
                    torch.cuda.synchronize(cuda_dev)
                    stage_blob = torch.empty(num_buffers * slot_cap_bytes, dtype=torch.uint8, device=cuda_dev)

                buf_idx = slot_idx % num_buffers
                base = buf_idx * slot_cap_bytes
                stage_views = [
                    stage_blob[base + off : base + off + nb].view(dtype).view(shape)
                    for (off, nb, shape, dtype) in layout
                ]

                for lin, sv in zip(lins, stage_views):
                    inner = lin.inner
                    inner.trellis = sv
                    inner.bc = ext.BC_LinearEXL3(
                        inner.trellis,
                        inner.suh,
                        inner.svh,
                        inner.K,
                        inner.bias,
                        inner.mcg,
                        inner.mul1,
                        g_tensor_cache.get(*inner.bsz1_xh_args),
                    )
                    lin._lora_graph_src = ()

                mlp.load_local(cuda_dev, 0)
                slots.append(
                    _OffloadedSlot(
                        slot_idx=slot_idx,
                        layer_idx=module.layer_idx,
                        buf_idx=buf_idx,
                        mlp=mlp,
                        arena=arena,
                        host_blob=host_blob,
                        blob_bytes=blob_bytes,
                        orig_forward=mlp.forward,
                    )
                )

            if attached_modules:
                model._load_attached(attached_modules.get(idx, ()), device)

        if slots:
            slots.sort(key=lambda s: s.slot_idx)
            net_saved_bytes = max(0, sum(s.blob_bytes for s in slots) - num_buffers * slot_cap_bytes)
            prefetcher = AsyncMLPPrefetcher(
                device=cuda_dev,
                stage_blob=stage_blob,
                slot_cap_bytes=slot_cap_bytes,
                num_buffers=num_buffers,
                slots=slots,
                mode=mode,
                net_saved_bytes=net_saved_bytes,
            )
            for s in slots:
                sid = s.slot_idx

                def _make_fwd(slot_id: int):
                    def _fwd(self_mlp, x, params, out_dtype=None):
                        return prefetcher.run_slot(slot_id, x, params, out_dtype)
                    return _fwd

                s.mlp.forward = types.MethodType(_make_fwd(sid), s.mlp)

            if not hasattr(model, "_async_mlp_prefetchers"):
                model._async_mlp_prefetchers = []
            model._async_mlp_prefetchers.append(prefetcher)
            state["prefetcher"] = prefetcher
            torch.cuda.synchronize(cuda_dev)
            gc.collect()
            torch.cuda.empty_cache()

    model._load_single = _load_single_async
    return state


class CacheLayer_quant_sysmem(CacheLayer_quant):
    """CacheLayer_quant with zero-copy mapped host-RAM backing for global (non-SWA) layers.

    Frees ~936 MiB VRAM at 262K K4V4 (~1.66 GiB at K8V8) on Muse Glimmer 1.5 while keeping
    all 39 SWA layers resident in VRAM and streaming only populated KV pages over PCIe.
    """

    @classmethod
    def can_sysmem(cls, attention) -> bool:
        return attention is not None and getattr(attention, "sliding_window", -1) <= 0

    def __init__(
        self,
        config,
        attention,
        cache_id: int,
        max_num_tokens: int,
        k_bits: int,
        v_bits: int,
        compand_a: float = 0.0,
        sysmem: bool = False,
    ):
        super().__init__(config, attention, cache_id, max_num_tokens, k_bits, v_bits, compand_a=compand_a)
        self.sysmem = bool(sysmem) and self.can_sysmem(attention)
        self._arena = None
        self._host_slices = None

    def alloc(self, device: torch.device):
        if not self.sysmem or not self.shape:
            super().alloc(device)
            return
        self.device = device
        specs = [
            (self.qshape_k, torch.int),
            (self.qshape_v, torch.int),
            (self.qshape_s, torch.half),
            (self.qshape_s, torch.half),
        ]
        self._arena, self._host_slices, views = alloc_sysmem_views(
            specs,
            device,
            what=f"Quant sysmem KV cache (layer {getattr(self.attention, 'layer_idx', '?')})",
        )
        for h in self._host_slices:
            h.zero_()
        self.qk, self.qv, self.sk, self.sv = views

    def free(self):
        super().free()
        self._host_slices = None
        if self._arena is not None:
            self._arena.close()
            self._arena = None

    def storage_size(self):
        if self.sysmem:
            return 0
        return super().storage_size()
