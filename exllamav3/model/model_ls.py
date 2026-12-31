from __future__ import annotations
from typing import Callable
import os
import torch

from ..modules.attn import prepare_for_attn
from ..modules.hyperconnections import hc_flush
from ..cache.recurrent_util import prepare_for_recurrence
from ..util.memory import (
    set_memory_fraction_reserve,
    set_memory_fraction_use,
    unset_memory_fraction,
    check_expandable_segments,
    expandable_segments_enabled,
    free_mem,
    device_mem_info,
    gc_paused,
)
from ..util.progress import ProgressBar
from ..util.tensor import g_tensor_cache
from .config import Config
from abc import ABC, abstractmethod

# Free memory the allocator may hold while the autosplit loader brings in the next module
AUTOSPLIT_MAX_CACHED = 256 << 20


class _LSDeviceContext:
    """
    Keeps the per-thread CUDA current device on the module's device across a layer-split module
    loop. Module.prepare_for_device moves the tensor and stock ext wrappers self-guard on it,
    so keeping the ambient device aligned prevents unguarded launches (new kernels, Triton
    helpers, capture code) from running on the wrong device.

    Modules are device-contiguous, so this costs at most one exchange per device transition plus
    one restore. Uses _exchange_device / _maybe_exchange_device (matching torch.cuda.device):
    restoring never creates a CUDA context on an idle device (e.g. cuda:0 under -gs 0,24,24).
    """
    __slots__ = ("prev", "cur")

    def __init__(self):
        self.prev = -1
        self.cur = -1

    def enter(self, device):
        if device is None or getattr(device, "type", None) != "cuda":
            return
        idx = device.index if device.index is not None else torch.cuda.current_device()
        if idx == self.cur:
            return
        prev = torch.cuda._exchange_device(idx)
        if self.cur == -1:
            self.prev = prev
        self.cur = idx

    def restore(self):
        if self.cur != -1:
            torch.cuda._maybe_exchange_device(self.prev)
            self.cur = -1


def _unload_keep_pinned(module):
    """Unload a module but leave its children placed on the split's attention device (caps["attn_device"],
    loaded ahead of it by _load_autosplit) where they are"""
    keep = [(i, m) for i, m in enumerate(module.modules) if m.caps.get("attn_device") and m.device is not None]
    for _, m in reversed(keep):
        module.modules.remove(m)
    try:
        module.unload()
    finally:
        for i, m in keep:
            module.modules.insert(i, m)


def _autosplit_tap_counts(export_state_layers) -> dict[int, int]:
    """
    Collapse layer tap specs (int layer indices or (layer_idx, instance) pairs for looped models)
    into per-layer export counts. Autosplit runs each module once (instance 0), so any tapped
    instance keys on layer_idx and extra tapped passes on the same layer add matching copies.
    """
    counts: dict[int, int] = {}
    if not export_state_layers:
        return counts
    seen = set()
    for entry in export_state_layers:
        pair = entry if isinstance(entry, tuple) else (entry, 0)
        if pair not in seen:
            seen.add(pair)
            counts[pair[0]] = counts.get(pair[0], 0) + 1
    return counts


class Model_LSMixin(ABC):

    def __init__(self):
        pass


    @abstractmethod
    def get_layer_instances(self, layer_idx) -> tuple:
        ...


    @staticmethod
    def _load_attached(modules: list, device: torch.device, max_chunk_size: int | None = None):
        """
        Load another model's modules (a drafter placed by this model's loader, see Model.load_gen) on a
        device, through their own checkpoint's deferred-load arena
        """
        for module in modules:
            defer = module.can_defer_load()
            with gc_paused():
                if defer:
                    module.config.stc.begin_deferred_load(arena = True)
                try:
                    if max_chunk_size is not None:
                        module.load(device, max_chunk_size = max_chunk_size)
                    else:
                        module.load(device)
                    if defer:
                        module.config.stc.end_deferred_load()
                except BaseException:
                    if defer:
                        module.config.stc.abort_deferred_load()
                    raise


    def _load_single(
        self,
        progressbar: bool,
        device: torch.device,
        config: Config,
        modules: list,
        verbose: bool,
        attached_modules: dict[int, list] | None = None,
    ):
        if device.type == "cuda":
            check_expandable_segments(device)
        pin = config.infer_params.vision_pinned and getattr(self, "component", "text") == "vision"
        with ProgressBar(f"Loading" if progressbar else None, len(modules)) as progress:
            for idx, module in enumerate(modules):
                defer = module.can_defer_load()
                with gc_paused():
                    if defer:
                        # Pinned modules leave the arena alone: their slab slices would keep whole
                        # blocks resident after the weights move to host memory
                        config.stc.begin_deferred_load(arena = not pin)
                    module.load(torch.device("cpu") if module.caps.get("prefer_cpu") else device)
                    if defer:
                        config.stc.end_deferred_load()
                if pin:
                    # After the deferred fills have landed: linear weights move to pinned host
                    # memory (zero-copy aliases), everything else stays put
                    module.pin_linears()
                for h in getattr(config, "moe_cpu_hosts", {}).values():
                    h.commit_module(module.key)
                if attached_modules:
                    self._load_attached(attached_modules.get(idx, ()), device)
                progress.update(idx + 1)


    def default_load_shape_dtype(self, chunk_size):
        return (1, chunk_size), torch.long


    def default_load_params(self, chunk_size):
        return {"input_ids": torch.zeros((1, chunk_size), dtype = torch.long)}


    def _load_autosplit(
        self,
        progressbar: bool,
        reserve_per_device: list[int] | None,
        use_per_device: list[int] | None,
        active_devices: list[int],
        max_chunk_size: int,
        max_output_size: int,
        max_output_factor: int,
        callback_sync: Callable[[int, int], None],
        generator: bool,
        config: Config,
        modules: list,
        verbose: bool,
        max_batch_size: int,
        cache_weakrefs: dict,
        autosplit_no_forward: bool,
        export_state_layers: set[int | tuple[int, int]] | None = None,
        attached_modules: dict[int, list] | None = None,
        attn_device: torch.device | str | int | None = None,
        export_state_norm_keys: set[str] | None = None,
    ):
        touched_devices = []
        params = self.default_load_params(max_chunk_size)
        completed = False
        try:
            yield from self._load_autosplit_body(
                progressbar = progressbar,
                reserve_per_device = reserve_per_device,
                use_per_device = use_per_device,
                active_devices = active_devices,
                max_chunk_size = max_chunk_size,
                max_output_size = max_output_size,
                max_output_factor = max_output_factor,
                callback_sync = callback_sync,
                generator = generator,
                config = config,
                modules = modules,
                verbose = verbose,
                max_batch_size = max_batch_size,
                cache_weakrefs = cache_weakrefs,
                autosplit_no_forward = autosplit_no_forward,
                export_state_layers = export_state_layers,
                attached_modules = attached_modules,
                attn_device = attn_device,
                export_state_norm_keys = export_state_norm_keys,
                touched_devices = touched_devices,
                params = params,
            )
            completed = True
        finally:
            if not completed:
                config.stc.abort_deferred_load()
            if touched_devices:
                unset_memory_fraction(touched_devices)
            recurrent_states = params.get("recurrent_states")
            if recurrent_states is not None:
                for rs in recurrent_states:
                    rs.free()
            stcs = {id(config.stc): config.stc}
            if attached_modules:
                for am_list in attached_modules.values():
                    for am in am_list:
                        stcs[id(am.config.stc)] = am.config.stc
            for stc in stcs.values():
                stc.close()


    def _load_autosplit_body(
        self,
        progressbar: bool,
        reserve_per_device: list[int] | None,
        use_per_device: list[int] | None,
        active_devices: list[int],
        max_chunk_size: int,
        max_output_size: int,
        max_output_factor: int,
        callback_sync: Callable[[int, int], None],
        generator: bool,
        config: Config,
        modules: list,
        verbose: bool,
        max_batch_size: int,
        cache_weakrefs: dict,
        autosplit_no_forward: bool,
        export_state_layers: set[int | tuple[int, int]] | None,
        attached_modules: dict[int, list] | None,
        attn_device: torch.device | str | int | None,
        export_state_norm_keys: set[str] | None,
        touched_devices: list[int],
        params: dict,
    ):
        current_device_i = 0
        backup_shape, backup_dtype = self.default_load_shape_dtype(max_chunk_size)
        dummy_state = None
        prev_load_device = None
        # The measuring forwards below exist to observe VRAM allocation; modules with CPU-side
        # compute (CPU-offloaded experts) can skip the host work when they see this flag
        params["autosplit_measure"] = True
        # Layers and final norms a draft model taps: their exported states accumulate in params over
        # the measuring forwards, so each stays allocated on its device as it does through a real
        # forward. Looped targets tap (layer_idx, instance) pairs; autosplit runs each module once at
        # instance 0, so map every tapped instance onto layer_idx and retain extra copies if a layer
        # is tapped on more than one pass
        tap_counts = _autosplit_tap_counts(export_state_layers)
        if tap_counts:
            params["export_state_layers"] = set(tap_counts)
        if export_state_norm_keys:
            params["export_state_norm_keys"] = set(export_state_norm_keys)
        # Modules of a drafter that loads alongside (Model.load_gen), keyed by the module here they
        # follow onto its device. They take their share of the device's budget right after it, and
        # go with it when it moves on
        attached_modules = attached_modules or {}

        # Simulate cached/recurrent path while loading with cache
        cl = [m for m in self if m.caps.get("kv_cache")]
        if cl:
            c0 = cl[0].cache_layers[0] if len(cl[0].cache_layers) else None
            if c0:
                cache = cache_weakrefs[c0.cache_id]()
                params.update({
                    "attn_mode": "flash_attn",
                    "cache": cache,
                    "past_len": 0,
                    "batch_shape": (1, max_chunk_size),
                })
                prepare_for_attn(torch.zeros((1, max_chunk_size), dtype = torch.long), params)
                rl = [m for m in self if m.caps.get("recurrent_cache")]
                if rl:
                    prepare_for_recurrence(None, params, self)

        # Per device: the budget the memory fraction enforces, and the largest transient any
        # measuring forward has needed there. A module's forward only proves that ITS transient
        # still fits; every module already on the device needs its own at runtime, so a device
        # is closed when its remaining headroom no longer covers the largest one seen
        device_budget = {}
        max_transient = {}
        # Physical margin on top of the largest measured transient: the measure is per module,
        # while a real forward also carries what the caller keeps live around it (recurrent
        # test states, gathered embeddings, allocator slack), so a device packed to exactly one
        # transient of headroom fails on the first real chunk
        autosplit_margin = int(os.environ.get("EXL3_AUTOSPLIT_MARGIN_MB", 256)) << 20
        autosplit_prepare = os.environ.get("EXL3_AUTOSPLIT_PREPARE", "1") != "0"

        # Modules the architecture pins to one device (caps["attn_device"]: attention layers that read
        # K/V pools and selections owned by earlier layers) load first, all on the attention device, and
        # the main loop below leaves them where they are: Module.load skips a placed child, and a block
        # rolled back after an OoM keeps them (_unload_keep_pinned). Their transients are measured on
        # that device during the blocks' measuring forwards, since a block's forward runs its attention
        # there wherever the block itself lands
        pinned = [sm for module in modules for sm in module if sm.caps.get("attn_device")]
        attn_dev = None
        if pinned:
            attn_dev = torch.device(active_devices[0]) if attn_device is None else torch.device(attn_device)
            if attn_dev.type != "cuda" or attn_dev.index not in active_devices:
                raise ValueError(f"attn_device {attn_dev} is not one of the split's devices {active_devices}")
            i = attn_dev.index
            touched_devices.append(i)
            if reserve_per_device is not None:
                device_budget[i] = set_memory_fraction_reserve(reserve_per_device[i], i)
            elif use_per_device is not None:
                device_budget[i] = set_memory_fraction_use(use_per_device[i], i)
            else:
                raise RuntimeError("Logic error")
            try:
                with gc_paused():
                    for sm in pinned:
                        defer = sm.can_defer_load()
                        if defer:
                            config.stc.begin_deferred_load()
                        sm.load(attn_dev, max_chunk_size = max_chunk_size)
                        if defer:
                            config.stc.end_deferred_load()
            except Exception as e:
                config.stc.abort_deferred_load()
                if e.__class__.__name__ == "OutOfMemoryError" or "out of memory" in str(e):
                    raise RuntimeError(
                        f"Insufficient VRAM on {attn_dev} for the {len(pinned)} attention modules pinned there: "
                        f"{str(e).splitlines()[0][:200]}"
                    ) from e
                raise
            if verbose:
                print(f" -- autosplit: {len(pinned)} pinned modules on {attn_dev}, "
                      f"{torch.cuda.memory_allocated(attn_dev) >> 20} MiB allocated")

        with ProgressBar(f"Loading (LS)" if progressbar else None, len(modules)) as progress:

            for idx, module in enumerate(modules):

                if callback_sync: callback_sync(idx, len(modules))
                if generator: yield idx, len(modules)

                # Narrow state to max_output_size for logit output layer. When a live dummy state
                # exists, refresh the backup from it: backup_shape still holds the state that
                # ENTERED the previous module, which can have a different rank (e.g. a
                # hyper-connection stream stack ahead of a final mixer)
                is_logits_layer = module.caps.get("logits_output")
                if is_logits_layer and not autosplit_no_forward:
                    if dummy_state is not None:
                        dummy_state = dummy_state[:, :max_output_size]
                        backup_shape = dummy_state.shape
                        backup_dtype = dummy_state.dtype
                    else:
                        b, c, *rest = backup_shape
                        backup_shape = (b, min(max_output_size, c), *rest)

                while True:
                    try:
                        # Select device
                        load_device = torch.device("cpu") if module.caps.get("prefer_cpu") else \
                            torch.device(active_devices[current_device_i])
                        x_device = torch.device("cpu") if module.caps.get("prefer_cpu") or module.caps.get("x_cpu") else \
                            torch.device(active_devices[current_device_i])

                        # Set VRAM limit if new device (skip devices already budgeted, e.g. attn_dev,
                        # because set_memory_fraction_use adds current memory_reserved on top of use)
                        if load_device != torch.device("cpu") and load_device != prev_load_device:
                            prev_load_device = load_device
                            i = active_devices[current_device_i]
                            if i not in device_budget:
                                if i not in touched_devices:
                                    touched_devices.append(i)
                                if reserve_per_device is not None:
                                    device_budget[i] = set_memory_fraction_reserve(reserve_per_device[i], i)
                                elif use_per_device is not None:
                                    device_budget[i] = set_memory_fraction_use(use_per_device[i], i)
                                else:
                                    raise RuntimeError("Logic error")

                        # (Re)create or backup hidden state (metadata)
                        if dummy_state is None:
                            dummy_state = torch.zeros(backup_shape, dtype = backup_dtype, device = x_device)
                        else:
                            backup_shape = dummy_state.shape
                            backup_dtype = dummy_state.dtype

                        num_exports = len(params.get("export_states") or [])
                        prev_gr_export_next = params.get("_gr_export_next")
                        load_statics_before = set(g_tensor_cache.cache)

                        # Without expandable segments, give back what the last measuring forward left in the
                        # allocator. Otherwise the weights settle in it, and what remains of its blocks is
                        # too small for later forwards
                        if load_device.type == "cuda" and torch.cuda.memory_reserved(load_device) - \
                                torch.cuda.memory_allocated(load_device) > AUTOSPLIT_MAX_CACHED and \
                                not expandable_segments_enabled(load_device):
                            with torch.cuda.device(load_device):
                                torch.cuda.empty_cache()

                        # Load module
                        defer = module.can_defer_load()
                        pin = config.infer_params.vision_pinned and \
                            getattr(self, "component", "text") == "vision"
                        with gc_paused():
                            if defer:
                                # Pinned modules leave the arena alone (see _load_single)
                                config.stc.begin_deferred_load(arena = not pin)
                            module.load(load_device, max_chunk_size = max_chunk_size)
                            if defer:
                                # Keep the arena snapshot until the measuring forward and headroom
                                # checks pass, so a post-load OOM rollback returns newly opened
                                # 128 MiB slab blocks instead of pinning them on the spilled device
                                config.stc.end_deferred_load(keep_snapshot = True)
                        if pin:
                            # Before the measuring forward, so the VRAM accounting reflects the
                            # pinned (host-resident) weights
                            module.pin_linears()

                        # Forward dummy state through module. The forward runs the real cached
                        # attention path, so any dequant temporaries a quantized cache layer
                        # still needs are allocated (and accounted) here
                        if self.caps.get("autosplit_load_fwd", True) and not autosplit_no_forward:
                            measure = load_device.type == "cuda"
                            # Resident state the module would otherwise create inside the
                            # measuring window (and be budgeted for twice) is allocated first
                            if autosplit_prepare:
                                for sm in module:
                                    sm.autosplit_prepare(params)
                            attn_measure = attn_dev is not None and attn_dev != load_device
                            if attn_measure:
                                torch.cuda.reset_peak_memory_stats(attn_dev)
                                attn_alloc_before = torch.cuda.memory_allocated(attn_dev)
                            if measure:
                                torch.cuda.reset_peak_memory_stats(load_device)
                                alloc_before = torch.cuda.memory_allocated(load_device)
                                in_bytes = dummy_state.untyped_storage().nbytes() if dummy_state.device == load_device else 0
                                statics_before = set(g_tensor_cache.cache)
                            dummy_state = module.prepare_for_device(dummy_state, params)
                            dummy_state = module.forward(dummy_state, params)
                            for sm in module:
                                sm.autosplit_extra_measure(params)
                            if attn_measure:
                                # The pinned attention ran on its own device: its transient counts
                                # there, and moving this block elsewhere would not help, so a
                                # shortfall is final
                                ai = attn_dev.index
                                transient = max(0, torch.cuda.max_memory_allocated(attn_dev) - attn_alloc_before)
                                max_transient[ai] = max(max_transient.get(ai, 0), transient)
                                alloc_now = torch.cuda.memory_allocated(attn_dev)
                                free_now, _ = device_mem_info(attn_dev)
                                reusable = free_now + torch.cuda.memory_reserved(attn_dev) - alloc_now
                                if alloc_now + max_transient[ai] > device_budget[ai]:
                                    budget_left = max(0, device_budget[ai] - alloc_now)
                                    raise RuntimeError(
                                        f"Insufficient VRAM budget on attention device cuda:{ai}: "
                                        f"{budget_left >> 20} MiB of budget headroom left "
                                        f"({alloc_now >> 20} / {device_budget[ai] >> 20} MiB allocated) "
                                        f"for the largest transient measured on it ({max_transient[ai] >> 20} MiB)"
                                    )
                                if reusable < max_transient[ai] + autosplit_margin:
                                    raise RuntimeError(
                                        f"Insufficient VRAM on attention device cuda:{ai}: {reusable >> 20} MiB of "
                                        f"physical headroom left for the largest transient measured on it "
                                        f"({max_transient[ai] >> 20} MiB) plus the {autosplit_margin >> 20} MiB margin"
                                    )
                            if measure:
                                i = load_device.index
                                transient = max(0, torch.cuda.max_memory_allocated(load_device) - alloc_before)
                                # Net growth beyond the output replacing the input: state a hook
                                # could have allocated in autosplit_prepare instead. Small
                                # remainders are expected (first-use library workspaces, bounded
                                # selection slabs, selections threaded to the shared layers)
                                out_bytes = dummy_state.untyped_storage().nbytes() if dummy_state.device == load_device else 0
                                resident = torch.cuda.memory_allocated(load_device) - alloc_before - out_bytes + in_bytes
                                if verbose and resident > (16 << 20):
                                    new_statics = [(k.split("/")[-1], v.numel() * v.element_size())
                                                   for k, (_, v) in g_tensor_cache.cache.items() if k not in statics_before]
                                    new_statics.sort(key = lambda t: -t[1])
                                    tags = ", ".join(f"{t} {n >> 20} MiB" for t, n in new_statics[:6] if n >= (1 << 20))
                                    print(f" !! autosplit: {module.key} left {resident >> 20} MiB resident during its "
                                          f"measuring forward (budgeted as transient too)" + (f": {tags}" if tags else ""))

                                extra_taps = tap_counts.get(getattr(module, "layer_idx", None), 0) - 1
                                if extra_taps > 0 and len(params.get("export_states") or []) > num_exports:
                                    exported = params["export_states"][-1]
                                    for _ in range(extra_taps):
                                        params["export_states"].append(torch.empty_like(exported))

                                max_transient[i] = max(max_transient.get(i, 0), transient)
                                # Models with mixed layer type and dramatically different transient memory requirements
                                # per layer break the assumption that if layer n fits and subsequently layer n+1 also
                                # fits, then layer n will continue to work even with the weights of layer n+1 loaded
                                if torch.cuda.memory_allocated(load_device) + max_transient[i] > device_budget[i]:
                                    raise torch.cuda.OutOfMemoryError(
                                        f"autosplit: cuda:{i} has no headroom left for the largest "
                                        f"transient measured on it ({max_transient[i] >> 20} MiB)"
                                    )
                                # The same check against the device itself: a split budget at or
                                # above the card's size plans against VRAM the CUDA context, the
                                # loaded kernels and other processes hold (several hundred MiB),
                                # and a load that passes the budget check then fails on the first
                                # real forward. What the largest transient can still draw on is the
                                # free device memory plus the allocator's reserved-but-unallocated
                                # pool
                                free_now, _ = device_mem_info(load_device)
                                reusable = free_now + torch.cuda.memory_reserved(load_device) - \
                                    torch.cuda.memory_allocated(load_device)
                                if reusable < max_transient[i] + autosplit_margin:
                                    raise torch.cuda.OutOfMemoryError(
                                        f"autosplit: cuda:{i} has {reusable >> 20} MiB of physical headroom "
                                        f"left, below the largest transient measured on it "
                                        f"({max_transient[i] >> 20} MiB) plus the {autosplit_margin >> 20} MiB "
                                        f"margin (EXL3_AUTOSPLIT_MARGIN_MB)"
                                    )

                        # Modules riding along on this device: loaded now, so the headroom check
                        # below sees them (they run no measuring forward of their own)
                        attached = attached_modules.get(idx, ())
                        if attached:
                            self._load_attached(attached, load_device, max_chunk_size)
                            if load_device.type == "cuda" and max_transient.get(load_device.index):
                                i = load_device.index
                                if torch.cuda.memory_allocated(load_device) + max_transient[i] > device_budget[i]:
                                    raise torch.cuda.OutOfMemoryError(
                                        f"autosplit: cuda:{i} has no headroom left for the largest "
                                        f"transient measured on it ({max_transient[i] >> 20} MiB) with "
                                        f"the attached modules loaded"
                                    )

                        # Account for max_output_factor after last layer
                        extra_dummy_out_states = None
                        if is_logits_layer:
                            extra_dummy_out_states = [
                                torch.empty_like(dummy_state)
                                for _ in range(max_output_factor - 1)
                            ]

                        # Dereference extra dummy tensors
                        extra_dummy_out_states = None

                        # We're good. Commit the arena snapshot and, for CPU-offloaded MoE layers,
                        # wait for the worker process to finish loading this module's expert weights
                        # before advancing, so load progress stays honest and rollbacks can't outrun
                        # the child
                        config.stc.commit_deferred_load()
                        for h in getattr(config, "moe_cpu_hosts", {}).values():
                            h.commit_module(module.key)
                        fail = False
                        progress.update(idx + 1)

                    # We're not good
                    except Exception as e:
                        config.stc.abort_deferred_load()
                        if e.__class__.__name__ == "OutOfMemoryError" or \
                            "CUDA out of memory" in str(e) or \
                            "HIP out of memory" in str(e):
                            # An allocation that failed on the attention device (the block's pinned
                            # attention ran there) is not cured by moving the block: that device is short
                            if attn_dev is not None and attn_dev != load_device and (
                                f"GPU {attn_dev.index} " in str(e) or
                                torch.cuda.max_memory_allocated(attn_dev) + autosplit_margin >= device_budget[attn_dev.index]
                            ):
                                raise RuntimeError(
                                    f"Insufficient VRAM on attention device {attn_dev} for the pinned attention "
                                    f"modules and their transients: {str(e).splitlines()[0][:200]}"
                                ) from e
                            # Exception object will hold references to tensors so we can't free them here
                            fail = True
                            if verbose:
                                print(f" -- autosplit: {module.key} does not fit on {load_device}: {str(e).splitlines()[0][:200]}")
                        else:
                            raise

                    # Module failed to load with an OoM error, so advance to the next device if possible
                    if fail:
                        _unload_keep_pinned(module)
                        for am in attached_modules.get(idx, ()):
                            am.config.stc.abort_deferred_load()
                            am.unload()
                            if load_device.type == "cuda":
                                am.config.stc.release_arena(load_device.index)
                        if load_device.type == "cuda":
                            # No further modules will allocate on load_device; drop its open-block
                            # list so no slabs stay pinned beyond live weights on that device
                            config.stc.release_arena(load_device.index)
                        # Drop any static buffers allocated solely by the failed attempt so they
                        # don't stay pinned on the rejected device
                        for k in list(g_tensor_cache.cache):
                            if k not in load_statics_before:
                                del g_tensor_cache.cache[k]
                        dummy_state = None
                        # States the failed attempt exported belong to the module now retried elsewhere
                        if params.get("export_states"):
                            del params["export_states"][num_exports:]
                        if prev_gr_export_next is None:
                            params.pop("_gr_export_next", None)
                        else:
                            params["_gr_export_next"] = prev_gr_export_next
                        if "recurrent_states" in params:
                            for rs in params["recurrent_states"]:
                                rs.reset()

                        free_mem()
                        current_device_i += 1
                        if current_device_i >= len(active_devices):
                            raise RuntimeError("Insufficient VRAM in split for model and cache")
                        continue

                    # On to next module
                    break

            if callback_sync: callback_sync(len(modules), len(modules))
            if generator: yield len(modules), len(modules)

            dummy_state = None
            if verbose:
                for i in touched_devices:
                    print(f" -- autosplit: cuda:{i} largest measured transient {max_transient.get(i, 0) >> 20} MiB, "
                          f"{torch.cuda.mem_get_info(i)[0] >> 20} MiB free after load")

        self.active_devices = active_devices

        # Python will not run anything in an async function without at least one yield statement
        if 'yield' in locals():
            yield


    @property
    def last_kv_end(self) -> int:
        """End of the modules a prefill runs, in fwd_modules"""
        for i, (_, instance, idx) in enumerate(self.fwd_modules):
            if (idx, instance) == self.last_kv_module_idx_instance:
                return i + 1
        return len(self.fwd_modules)


    def run_section(self, x: torch.Tensor, params: dict, a: int, b: int, prefill: bool) -> torch.Tensor:
        """Run fwd_modules[a:b] of a prefill, or of a forward"""
        from ..modules.transformer import TransformerBlock
        mods = self.fwd_modules
        ctx = _LSDeviceContext()
        try:
            if prefill:
                for i in range(a, b):
                    module, instance, idx = mods[i]
                    params["layer_instance"] = instance
                    params["prefill"] = (idx, instance) == self.last_kv_module_idx_instance
                    ctx.enter(module.device)
                    x = module.prepare_for_device(x, params)
                    patched = "forward" in module.__dict__
                    if patched:
                        pending = params.pop("resid_pending", None)
                        if pending is not None:
                            x += pending
                        if "hc_pending" in params:
                            hc_flush(params)
                    # Fold this block's MLP residual add into the next block's input norm (same section & device)
                    nxt = mods[i + 1][0] if i + 1 < b else None
                    params["resid_defer"] = (
                        not patched and type(module) is TransformerBlock and
                        type(nxt) is TransformerBlock and nxt.device == module.device and
                        "forward" not in nxt.__dict__
                    )
                    x = module.forward(x, params)
                params.pop("resid_defer", None)
                pending = params.pop("resid_pending", None)
                if pending is not None:
                    x += pending
                return x

            for i in range(a, b):
                module, instance, idx = mods[i]
                params["layer_instance"] = instance
                if module.caps.get("logits_output") and (num := params.get("last_tokens_only")):
                    x = x[..., -num:, :].contiguous()
                ctx.enter(module.device)
                x = module.prepare_for_device(x, params)
                patched = "forward" in module.__dict__
                if patched:
                    pending = params.pop("resid_pending", None)
                    if pending is not None:
                        x += pending
                    if "hc_pending" in params:
                        hc_flush(params)
                # A block may leave its final residual add to the next block's input norm (same device)
                nxt = mods[i + 1][0] if i + 1 < b else None
                params["resid_defer"] = (
                    not patched and type(module) is TransformerBlock and
                    type(nxt) is TransformerBlock and nxt.device == module.device and
                    "forward" not in nxt.__dict__
                )
                x = module.forward(x, params)
            return x
        finally:
            ctx.restore()


    def prefill_ls(
        self,
        x: torch.Tensor,
        params: dict,
    ):
        for h in getattr(self.config, "moe_cpu_hosts", {}).values():
            h.begin_pass()
        self.run_section(x, params, 0, self.last_kv_end, True)
        hc_flush(params)
        params.pop("_gr_export_next", None)
        del params["prefill"]
        return None


    def forward_ls(
        self,
        x: torch.Tensor,
        params: dict,
    ):
        for h in getattr(self.config, "moe_cpu_hosts", {}).values():
            h.begin_pass()
        end = len(self.fwd_modules)
        if params.get("skip_lm_head"):
            for i in range(end - 1, -1, -1):
                if self.fwd_modules[i][0].caps.get("logits_output"):
                    end = i
                    break
        x = self.run_section(x, params, 0, end, False)
        hc_flush(params)
        params.pop("_gr_export_next", None)
        params.pop("resid_defer", None)
        pending = params.pop("resid_pending", None)
        if pending is not None:
            x += pending
        return x

