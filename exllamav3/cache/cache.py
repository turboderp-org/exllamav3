from __future__ import annotations
from abc import ABC, abstractmethod
from collections import deque
import math
import os
from typing import Type
import torch
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ..model import Model, Config
    from ..modules import Attention
import weakref


def alloc_sysmem_views(
    specs: list[tuple[tuple[int, ...], torch.dtype]],
    device: torch.device | str | int,
    what: str,
):
    """
    Allocate a single mapped PinnedArena backing all (shape, dtype) tensors in `specs`, returning
    (arena, host_slices, device_views).

    PinnedArena checks host MemAvailable (via check_host_memory / EXL3_HOST_MEM_RESERVE_MB) before
    mapping and registers the exact byte size with PORTABLE | MAPPED (required=True), avoiding
    PyTorch's power-of-two pinned-allocator bloat and returning the memory straight to the OS on
    arena.close(). Caller must drop all device_views and host_slices before calling arena.close().
    """
    dev = torch.device(device)
    if dev.type != "cuda":
        ts = [torch.zeros(shape, dtype = dtype, device = dev) for shape, dtype in specs]
        return None, ts, ts

    import math
    from ..ext import exllamav3_ext as ext
    from ..util.pinned_arena import PinnedArena

    align = 256
    offsets = []
    total = 0
    for shape, dtype in specs:
        nbytes = math.prod(shape) * dtype.itemsize
        offsets.append((total, nbytes))
        total = (total + nbytes + align - 1) // align * align

    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    with torch.cuda.device(dev_idx):
        arena = PinnedArena(total, what, mapped = True, required = True)
    host_slices = []
    dev_views = []
    try:
        for (shape, dtype), (off, nbytes) in zip(specs, offsets):
            h = arena.tensor[off : off + nbytes].view(dtype).view(shape)
            v = ext.pinned_cuda_view(h, dev_idx)
            host_slices.append(h)
            dev_views.append(v)
    except BaseException:
        dev_views.clear()
        host_slices.clear()
        arena.close()
        raise
    return arena, host_slices, dev_views

class CacheLayer(ABC):
    """
    Abstract interface for one model layer's cache storage.

    Cache implementations provide the backing tensors and copy/update operations for attention KV pages or
    cache-like layer state. The higher-level Cache class owns one CacheLayer per attention layer and calls this
    interface without needing to know whether the concrete storage is unquantized, quantized, recurrent, or split
    across devices.
    """

    def __init__(
        self,
        config: Config | None,
        attention: Attention,
        cache_id: int,
        max_num_tokens: int,
        **kwargs
    ):
        self.config = config
        self.attention = attention
        self.cache_id = cache_id
        self.max_num_tokens = max_num_tokens

    @abstractmethod
    def alloc(self, device: torch.device):
        pass

    @abstractmethod
    def free(self):
        pass

    @abstractmethod
    def get_kv(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor, sliding_window: int = -1) -> tuple:
        pass

    @abstractmethod
    def update_kv(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        pass

    @abstractmethod
    def update_kv_direct(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        # Write new contiguous K/V rows (bsz, length, kv_heads, head_dim) into the paged cache
        # at positions cache_seqlens..+length, without materializing full dequantized layers in
        # the case of a quantized cache
        pass

    @abstractmethod
    def copy_page(self, source: CacheLayer, from_page: int, to_page: int, num_tokens: int):
        pass

    @abstractmethod
    def get_tensors(self):
        pass

    def get_archive_tensors(self):
        """Tensors persisted for completed full pages in CPU/disk prefix cache tiers."""
        return self.get_tensors()

    def copy_align(self) -> int:
        """Token multiple a partial page copy has to end on."""
        return 1

    @abstractmethod
    def storage_size(self):
        pass

    @abstractmethod
    def overhead_size(self):
        pass

    @classmethod
    def can_sysmem(cls, attention) -> bool:
        """Whether this cache layer supports offloading its large KV/pool tensors to pinned host RAM."""
        return False

    @classmethod
    def can_sysmem_dense(cls, attention, **kwargs) -> bool:
        """
        Whether this cache layer supports the same offload on a dense attention layer. Kept apart from
        can_sysmem() because it is opt-in (sysmem_dense): with no indexer to pick rows, every pass reads the
        layer's whole context over PCIe. Takes the layer's constructor arguments as kwargs.
        """
        return False

    @abstractmethod
    def tp_export(self, plan):
        pass


class Cache:

    def __init__(
        self,
        model: Model,
        max_num_tokens: int,
        layer_type: Type[CacheLayer] | None = None,
        max_batch_size: int = 16,
        max_history: int = 0,
        recurrent_dtype: torch.dtype = torch.half,
        sysmem: bool | None = None,
        sysmem_num_layers: int | None = None,
        sysmem_dense: bool | None = None,
        **kwargs
    ):
        """
        Create cache for model

        :param model:
            Model for which to create the cache. Once created, the cache is tied to the model. Loading the model
            will create cache tensors and unloading the model will destroy them. To delete the cache itself without
            deleting the reference to the model, use detach_from_model

        :param layer_type:
            Cache layer class, CacheLayer_fp16 or CacheLayer_quant. Only affects global-attn transformer cache layers

        :param max_num_tokens:
            Max number of total tokens in the cache. Must be a multiple of the page size (256). For use with the
            dynamic generator, this is the total number of tokens that can be allocated across concurrent jobs. For
            batched inference, seq_len * batch_size <= max_num_tokens

        :param max_batch_size:
            Max number of recurrent state slots (max supported batch size for recurrent models)

        :param max_history:
            For recurrent models, the longest speculative pass (in draft tokens) a batch item can roll back: sizes
            the conv rings and the staged scan inputs the rewind replays from. For speculative decoding on
            recurrent models, this should be equal to the number of draft tokens. The recurrent state itself is
            two rows per batch item regardless of this value.

        :param recurrent_dtype:
            Storage dtype of the recurrent state of GatedDeltaNet and KDA layers: torch.half (default), or
            torch.float for twice the state pool and checkpoint size. The scans compute in fp32 either way and
            round once per pass on the store; on these layers fp16 storage moves next-token distributions no more
            than regrouping a prefill does. Mamba2 layers keep fp32 regardless: their state spans a far wider
            dynamic range (a quarter of it below fp16's normal range), and the per-step rounding accumulates over
            a long generation. bf16 is not offered, its 8-bit mantissa is far worse than fp16 here
        :param k_bits:
            If layer_type == CacheLayer_quant, bits per element of the quantized keys tensor

        :param v_bits:
            If layer_type == CacheLayer_quant, bits per element of the quantized values tensor

        :param sysmem:
            If True, offload large sparse KV pools (QSA K/V + raw_k, DSA CSA pools, sparse indexed MLA
            caches) to pinned host RAM accessed via zero-copy device views (pinned_cuda_view), keeping
            only the compact indexer planes in VRAM. Defaults to EXL3_SPARSE_KV_SYSMEM=1 (False if
            unset). Setting sysmem=False disables offload even if an environment variable is set

        :param sysmem_num_layers:
            Maximum number of eligible layers to offload to pinned host RAM (first N layers;
            -1 for all, 0 for none). When given (and sysmem is not False), enables sysmem offload for
            up to that many layers. Defaults to EXL3_SPARSE_KV_SYSMEM_LAYERS if set, else all eligible
            layers when sysmem is True

        :param sysmem_dense:
            If True, dense (full attention) layers of a CacheLayer_quant cache are eligible for sysmem offload
            too. All of such a layer's K/V go to host RAM, and every decode pass reads the layer's whole
            context back over PCIe, so the time per pass grows with context length. Only widens what sysmem /
            sysmem_num_layers apply to, does not enable the offload by itself. Defaults to
            EXL3_DENSE_KV_SYSMEM=1 (False if unset)
        """
        self.model = model
        # Set by Model.load() / cleared by Model.unload(): cache tensors are allocated by the
        # model loader (per layer, on the layer's device), so a cache is only usable after a
        # load of the model it was attached to at load time.
        self.initialized = False
        self.config = model.config
        self.max_num_tokens = max_num_tokens

        if sysmem is False:
            sysmem_budget = 0
        elif sysmem_num_layers is not None:
            sysmem_budget = int(sysmem_num_layers)
        elif sysmem is True:
            sysmem_budget = -1
        else:
            env_layers = os.environ.get("EXL3_SPARSE_KV_SYSMEM_LAYERS", "").strip()
            if env_layers:
                sysmem_budget = int(env_layers)
            elif os.environ.get("EXL3_SPARSE_KV_SYSMEM", "0") == "1":
                sysmem_budget = -1
            else:
                sysmem_budget = 0
        if sysmem_dense is None:
            sysmem_dense = os.environ.get("EXL3_DENSE_KV_SYSMEM", "0") == "1"

        from .fp16 import CacheLayer_fp16
        self.layer_type = layer_type or CacheLayer_fp16
        # self.recurrent_layer_type = recurrent_layer_type or RecurrentLayer_fp16

        # Attach transformer cache layers
        cl = self.model.get_cache_layers()
        self.num_layers = len(cl)
        self.layers = {}
        offloaded = 0
        for attn in cl:
            # Attention variants with a different cache geometry (MLA stores one latent plus one
            # shared rope key instead of per-head K/V) map the requested layer type to their own
            layer_type, layer_kwargs = (
                attn.cache_layer_type(self.layer_type, kwargs)
                if hasattr(attn, "cache_layer_type") else (self.layer_type, kwargs)
            )
            eligible = layer_type.can_sysmem(attn) or (
                sysmem_dense and layer_type.can_sysmem_dense(attn, **layer_kwargs)
            )
            for instance in self.model.get_layer_instances(attn.layer_idx):
                if eligible and (sysmem_budget < 0 or offloaded < sysmem_budget):
                    inst_kwargs = {**layer_kwargs, "sysmem": True}
                    if hasattr(layer_type, "default_hot_tokens") and "hot_tokens" not in inst_kwargs:
                        inst_kwargs["hot_tokens"] = layer_type.default_hot_tokens(
                            attn, max_batch_size, max_history, self.max_num_tokens
                        )
                    offloaded += 1
                else:
                    inst_kwargs = layer_kwargs
                self.layers[instance] = \
                    layer_type(self.config, attn, id(self), self.max_num_tokens, **inst_kwargs)
        self.sysmem = offloaded > 0
        self.sysmem_num_layers = offloaded

        # Attach recurrent (SWA/linear-attn) layers
        self.num_slots = max_batch_size
        self.max_history = max_history
        self.free_list = deque(range(self.num_slots))
        self.recurrent_state_cls = model.recurrent_state_cls

        rl = self.model.get_recurrent_layers()
        self.num_recurrent_layers = len(rl)
        self.recurrent_layers = {}
        for layer in rl:
            for instance in self.model.get_layer_instances(layer.layer_idx):
                # MLA window rings are stored like the paged MLA cache (fp16 or packed)
                if hasattr(layer, "make_layer_state"):
                    ls = layer.make_layer_state(self.layer_type, kwargs, max_batch_size, max_history, id(self))
                else:
                    ls = layer.layer_state_cls(layer, max_batch_size, max_history, id(self))
                if recurrent_dtype != torch.float and hasattr(ls, "set_state_dtype") and not getattr(layer, "mamba2", False):
                    ls.set_state_dtype(recurrent_dtype)
                self.recurrent_layers[instance] = ls

        # Attach
        self.recurrent_instances = {}
        self.attach_to_model()


    def attach_to_model(self, model: Model = None):
        """
        Attach cache to model. Registering the cache with the model (done automatically by the Cache constructor)
        is necessary in order to tie loading of the model to allocation of cache tensors. Multiple caches can be
        attached to the same model.
        """
        if model is None:
            model = self.model

        model.cache_weakrefs[id(self)] = weakref.ref(self)

        cl = model.get_cache_layers()
        for module in cl:
            for instance in self.model.get_layer_instances(module.layer_idx):
                layer = self.layers[instance]
                assert layer not in module.cache_layers, "Cannot attach cache twice to the same model."
                module.cache_layers.append(layer)

        rl = model.get_recurrent_layers()
        for module in rl:
            for instance in self.model.get_layer_instances(module.layer_idx):
                layer = self.recurrent_layers[instance]
                assert layer not in module.recurrent_layers, "Cannot attach cache twice to the same model."
                module.recurrent_layers.append(layer)


    def detach_from_model(self, model: Model = None):
        """
        Detach cache from model. Must be called if you want to delete a cache without deleting the model.
        """
        if model is None:
            model = self.model

        del model.cache_weakrefs[id(self)]

        cl = model.get_cache_layers()
        for module in cl:
            for instance in self.model.get_layer_instances(module.layer_idx):
                layer = self.layers[instance]
                module.cache_layers.remove(layer)

        rl = model.get_recurrent_layers()
        for module in rl:
            for instance in self.model.get_layer_instances(module.layer_idx):
                layer = self.recurrent_layers[instance]
                module.recurrent_layers.remove(layer)
        self.recurrent_instances = {}


    def get_layer(
        self,
        idx: int,
        cache_seqlens:
        torch.Tensor,
        block_table: torch.Tensor,
        sliding_window: int = -1,
        instance = None,
    ) -> tuple:
        """
        Return K/V tensors for cache layer, either reference to statically allocated tensors or temporary 
        tensors with dequantized keys/values in the case of a quantized cache
        """
        instance = instance or 0
        return self.layers[idx, instance].get_kv(cache_seqlens, block_table, sliding_window)


    def update_layer(
        self,
        idx: int,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int,
        instance: None,
    ):
        """
        Update cache layer. Quantizes updated keys/values in the case of a quantized cache, else this will
        be a no-op since attention will have updated a reference to the static paged cache.
        """
        instance = instance or 0
        return self.layers[idx, instance].update_kv(cache_seqlens, block_table, k, v, length)


    def update_layer_direct(
        self,
        idx: int,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int,
        instance = None,
    ):
        """
        Write new contiguous K/V rows (bsz, length, kv_heads, head_dim) into the cache at positions
        cache_seqlens..+length. Unlike get_layer/update_layer, a quantized cache quantizes the new
        rows in place and never materializes full dequantized layer tensors.
        """
        instance = instance or 0
        return self.layers[idx, instance].update_kv_direct(cache_seqlens, block_table, k, v, length)


    def copy_align(self) -> int:
        return math.lcm(*(layer.copy_align() for layer in self.layers.values()))


    def copy_page(
        self,
        target: Cache,
        from_page: int,
        to_page: int,
        num_tokens: int,
    ):
        """
        Copy one cache page. Only used for partial page reuse in prompt caching.
        """
        assert target == self or (not target.model.loaded_tp and not self.model.loaded_tp), \
            "Cannot copy pages between TP and non-TP caches, or between distinct TP caches."
        assert target.num_layers == self.num_layers
        if not self.model.loaded_tp:
            for instance, src in self.layers.items():
                dst = target.layers[instance]
                assert type(src) is type(dst)
                dst.copy_page(src, from_page, to_page, num_tokens)
        else:
            self.model.tp_cache_page_copy(id(self), from_page, to_page, num_tokens)


    def get_all_tensors(self):
        tensors = []
        for layer in self.layers.values():
            tensors += layer.get_tensors()
        return tensors


    def pages_rewritten(self, pages = None):
        """Notify layers that hold a VRAM hot cache over host pages that pages were rewritten externally."""
        for layer in self.layers.values():
            if layer is not None and hasattr(layer, "pages_rewritten"):
                layer.pages_rewritten(pages)


    def alloc_state(self, layer_instance, device: torch.Device):
        """
        Create recurrent state layer tensors on device
        """
        self.recurrent_layers[layer_instance].alloc()


    def free_state(self, layer_instance):
        """
        Remove recurrent state layer tensors from device
        """
        self.recurrent_layers[layer_instance].free()


    def get_new_state(self):
        """
        Allocate a new, empty state
        """
        assert len(self.free_list) > 0, "Cannot create new state: no available slots"
        handle = self.free_list.popleft()
        try:
            return self.recurrent_state_cls(
                self,
                handle,
                0,
                clear = True,
            )
        except BaseException:
            self.free_list.appendleft(handle)
            raise


    def get_test_state(self, position: int):
        """
        Allocate a new state for given position, for testing/benchmarking purposes. If position > 0 this will
        not be a valid recurrent state for the model.
        """
        assert len(self.free_list) > 0, "Cannot create new state: no available slots"
        handle = self.free_list.popleft()
        try:
            return self.recurrent_state_cls(
                self,
                handle,
                position,
                clear = True,
                test_state = True,
            )
        except BaseException:
            self.free_list.appendleft(handle)
            raise


    def new_from_stashed(self, stashed_state, position):
        """
        Allocate a new state from a stashed state
        """
        assert len(self.free_list) > 0, "Cannot create new state: no available slots"
        handle = self.free_list.popleft()
        try:
            return self.recurrent_state_cls(
                self,
                handle,
                position,
                clear = False,
                stashed = stashed_state
            )
        except BaseException:
            self.free_list.appendleft(handle)
            raise


    def release_state(self, state):
        """
        Return state to the pool
        """
        self.free_list.appendleft(state.slot)


    def reset_states(self):
        """
        Return every state slot to the pool. A Generator calls this when it takes ownership of the cache.
        """
        self.free_list = deque(range(self.num_slots))


    def get_recurrent_layer(
        self,
        layer_instance: tuple,
    ):
        return self.recurrent_layers[layer_instance]


    def get_all_recurrent_layers(self):
        return self.recurrent_layers
