"""Async CUDA-stream prefetching for offloaded ExLlamaV3 GatedMLP weights.

Replaces zero-copy mapped pinned reads (`GatedMLP.pin_linears()`, which stall SMs
on PCIe reads inside GEMM kernels) with:
  - Evenly spaced offloaded layers whose trellis weights live in page-locked host
    memory (`PinnedArena`, mapped=False) as one contiguous blob per layer.
  - One shared GPU staging buffer (118.8 MiB for full MLP, or 39.6 MiB for
    `down_proj`-only) whose device pointers never move, so `MultiLinear` and
    `BC_GatedMLP` CUDA graphs continue to work untouched at full GDDR7 speed.
  - A dedicated H2D `torch.cuda.Stream` synchronized via `torch.cuda.Event`
    (`ready_event` / `done_event`). As soon as offloaded layer `k` finishes on the
    compute stream, layer `(k + 1) % P` is asynchronously DMA'd into the staging
    buffer while the intervening resident GPU layers execute.

Use `install_async_mlp_loader(model, net_offload, mode="mlp")` *before*
`model.load(...)` so offloaded trellises are evacuated to pinned host memory
immediately as each layer loads (avoiding any peak-VRAM spike during startup).
"""

from __future__ import annotations

import gc
import math
import types
from dataclasses import dataclass

import torch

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

    Avoids index 0 (gives wrap-around prefetch from the previous step plenty of
    headroom) and index `num_layers - 1` (skipped on prefill chunks by
    `TransformerBlock.forward`).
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
    # Reserve a tail margin before lm_head/draft_fwd so the wrap-around H2D DMA finishes
    # before draft_fwd / dflash2_selector_tree PCIe reads, while keeping inner spans wide.
    # For 52L count=4 this picks [1, 15, 29, 43] (14-layer inner spans + 9-layer tail).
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


@dataclass
class _OffloadedSlot:
    slot_idx: int
    layer_idx: int
    mlp: GatedMLP
    arena: PinnedArena
    host_blob: torch.Tensor  # uint8 pinned host tensor of length `blob_bytes`
    orig_forward: object


class AsyncMLPPrefetcher:
    """Manages one shared GPU staging buffer and async H2D prefetch for `P` GatedMLPs."""

    def __init__(
        self,
        device: torch.device,
        stage_blob: torch.Tensor,
        slots: list[_OffloadedSlot],
        mode: str,
        net_saved_bytes: int,
    ):
        self.device = device
        self.stage_blob = stage_blob
        self.slots = slots
        self.mode = mode
        self.net_saved_bytes = net_saved_bytes
        self.copy_stream = torch.cuda.Stream(device=device)
        self.ready_event = torch.cuda.Event()
        self.done_event = torch.cuda.Event()
        self.staged_slot: int = -1

        if self.slots:
            self._stage_sync(0)

    @property
    def layer_indices(self) -> list[int]:
        return [s.layer_idx for s in self.slots]

    def _stage_sync(self, slot_idx: int):
        self.stage_blob.copy_(self.slots[slot_idx].host_blob, non_blocking=False)
        self.ready_event.record(torch.cuda.current_stream(self.device))
        self.staged_slot = slot_idx

    def _enqueue_prefetch(self, slot_idx: int, compute_stream: torch.cuda.Stream):
        self.done_event.record(compute_stream)
        self.copy_stream.wait_event(self.done_event)
        with torch.cuda.stream(self.copy_stream):
            self.stage_blob.copy_(self.slots[slot_idx].host_blob, non_blocking=True)
            self.ready_event.record(self.copy_stream)
        self.staged_slot = slot_idx

    def run_slot(self, slot_idx: int, x: torch.Tensor, params: dict, out_dtype=None):
        slot = self.slots[slot_idx]
        compute_stream = torch.cuda.current_stream(self.device)

        if self.staged_slot != slot_idx:
            self._enqueue_prefetch(slot_idx, compute_stream)

        compute_stream.wait_event(self.ready_event)
        out = slot.orig_forward(x, params, out_dtype)

        if len(self.slots) > 1:
            nxt = (slot_idx + 1) % len(self.slots)
            self._enqueue_prefetch(nxt, compute_stream)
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


def estimate_auto_async_mlp(
    model,
    cache=None,
    chunk_size: int = 1024,
    reserve_mib: int = 256,
    device: str | torch.device = "cuda:0",
    mode: str = "mlp",
) -> tuple[int, dict]:
    """Choose the minimum `net_offload` count so the model + KV cache + prefill scratch
    stay cleanly above `reserve_mib` of free VRAM given current desktop/GPU usage.

    Call right before `model.load(...)` (after draft model / draft cache are loaded).
    Returns `(net_offload, info_dict)`.
    """
    if mode not in ("mlp", "down"):
        raise ValueError(f"Unsupported async prefetch mode: {mode!r}")

    cuda_dev = torch.device(device)
    torch.cuda.empty_cache()
    free_b, total_b = torch.cuda.mem_get_info(cuda_dev)
    free_mib = free_b / (1024 * 1024)
    total_mib = total_b / (1024 * 1024)

    stc = getattr(model.config, "stc", None)
    weights_b = 0
    layer_trellis_b = 0
    tb_count = 0

    if stc is not None and hasattr(stc, "tensor_file_map") and hasattr(stc, "file_headers"):
        def _collect_prefixes(mod, out: list[str]):
            k = getattr(mod, "key", None)
            if k:
                out.append(k)
            for sub in getattr(mod, "modules", ()):
                _collect_prefixes(sub, out)

        gpu_prefixes: list[str] = []
        sample_mlp_prefix: str | None = None
        for mod in model.modules:
            if mod.caps.get("prefer_cpu"):
                continue
            _collect_prefixes(mod, gpu_prefixes)
            if isinstance(mod, TransformerBlock) and isinstance(mod.mlp, GatedMLP):
                tb_count += 1
                if sample_mlp_prefix is None and getattr(mod.mlp, "key", None):
                    sample_mlp_prefix = mod.mlp.key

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

        if sample_mlp_prefix is not None:
            want_suffix = ".down_proj.trellis" if mode == "down" else ".trellis"
            for k, fn in stc.tensor_file_map.items():
                if k.startswith(sample_mlp_prefix + ".") and k.endswith(want_suffix):
                    hdr = stc.file_headers.get(fn, {}).get(k)
                    if hdr and "data_offsets" in hdr:
                        a, b = hdr["data_offsets"]
                        layer_trellis_b += b - a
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
    layer_mib = layer_trellis_b / (1024 * 1024)
    # Empirically calibrated on RTX 5070 12 GB (Muse 30B 262K K4V4):
    # CUDA graphs + PyTorch allocator overhead ~240 MiB, peak prefill scratch ~290 + 0.32 * chunk_size MiB
    # (618 MiB @ chunk=1024, 454 MiB @ chunk=512).
    load_overhead_mib = 240.0
    scratch_mib = 290.0 + 0.32 * max(128, int(chunk_size))
    needed_mib = weights_mib + cache_mib + load_overhead_mib + scratch_mib + float(reserve_mib)
    deficit_mib = needed_mib - free_mib

    max_offload = max(0, tb_count - 2)
    if deficit_mib <= 0 or layer_mib <= 0 or max_offload == 0:
        net_offload = 0
    else:
        net_offload = min(max_offload, max(1, int(math.ceil(deficit_mib / layer_mib))))

    info = {
        "free_before_mib": round(free_mib, 1),
        "total_mib": round(total_mib, 1),
        "weights_mib": round(weights_mib, 1),
        "cache_mib": round(cache_mib, 1),
        "scratch_mib": round(scratch_mib, 1),
        "reserve_mib": float(reserve_mib),
        "layer_mib": round(layer_mib, 1),
        "deficit_mib": round(deficit_mib, 1),
        "net_offload": net_offload,
    }
    return net_offload, info


def install_async_mlp_loader(
    model,
    net_offload: int,
    mode: str = "mlp",
    layer_positions: list[int] | None = None,
) -> dict:
    """Hook `model._load_single` to offload `net_offload + 1` spaced GatedMLPs (or
    `down_proj`s) to pinned host memory during load with one shared GPU staging buffer
    and async CUDA-stream prefetching.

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
        chosen_pos = _select_spaced_indices(len(tb_mod_indices), net_offload + 1)

    if len(chosen_pos) < 2 and layer_positions is None:
        return {"prefetcher": None}

    offload_mod_order = [tb_mod_indices[p] for p in chosen_pos]
    offload_slot_by_mod = {mod_idx: slot_idx for slot_idx, mod_idx in enumerate(offload_mod_order)}

    state: dict = {
        "mode": mode,
        "chosen_positions": chosen_pos,
        "prefetcher": None,
    }

    def _load_single_async(progressbar, device, cfg, modules, verbose, attached_modules=None):
        stage_blob: torch.Tensor | None = None
        stage_views: list[torch.Tensor] | None = None
        layout: list[tuple[int, int, tuple[int, ...], torch.dtype]] | None = None
        blob_bytes = 0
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

                if layout is None:
                    layout = []
                    off = 0
                    for lin in lins:
                        assert isinstance(lin.inner, LinearEXL3), f"Expected LinearEXL3 for {lin.key}"
                        t = lin.inner.trellis
                        nb = t.numel() * t.element_size()
                        layout.append((off, nb, tuple(t.shape), t.dtype))
                        off = _align_up(off + nb)
                    blob_bytes = off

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
                    assert tuple(t.shape) == shape and t.dtype == dtype, (
                        f"Shape/dtype mismatch in {lin.key}: got {tuple(t.shape)} {t.dtype}, expected {shape} {dtype}"
                    )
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
                    stage_blob = torch.empty(blob_bytes, dtype=torch.uint8, device=cuda_dev)
                    stage_views = [
                        stage_blob[off : off + nb].view(dtype).view(shape)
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
                        mlp=mlp,
                        arena=arena,
                        host_blob=host_blob,
                        orig_forward=mlp.forward,
                    )
                )

            if attached_modules:
                model._load_attached(attached_modules.get(idx, ()), device)

        if slots:
            slots.sort(key=lambda s: s.slot_idx)
            net_saved_bytes = max(0, (len(slots) - 1) * blob_bytes)
            prefetcher = AsyncMLPPrefetcher(
                device=cuda_dev,
                stage_blob=stage_blob,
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
