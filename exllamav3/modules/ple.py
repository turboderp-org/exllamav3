from __future__ import annotations
from typing_extensions import override
import math
import os
import torch
import torch.nn.functional as F
from .module import Module
from .linear import Linear, has_runtime_lora, lora_epoch
from .rmsnorm import RMSNorm
from .ngram_embedding import NGramEmbedding
from .row_table import PREFETCH_MIN_TOKENS
from .hyperconnections import hc_flush
from ..ext import exllamav3_ext as ext
from ..model.model_tp_alloc import TPAllocation
from ..tokenizer.mm_embedding import FIRST_MM_EMBEDDING_INDEX
from ..model.config import Config
from ..util.tensor import get_for_device
from ..util.backend import ROCM
from ..cache.recurrent import host_copy

"""
PLE (per-layer embedding) injection layer (Qwen3.8-Flash-Next): feeds hashed n-gram features into
every residual stream of the hyper-connection stack.

The n-gram embedding (2560) projects to one key per stream (10240) and one shared value (2560).
Each stream's normed activation gates the value through a signed-sqrt dot-product gate, and a
depthwise DILATED causal conv (kernel ple_conv_kernel_size, dilation ngram_size) over the normed
gated values adds local lexical context. The layer's output is added to the raw stream stack by
the caller:  streams <- streams + ple(streams, token_history).

Recurrent state per sequence: the (kernel-1)*dilation trailing positions of the normed gated
values (conv_state), plus the ngram_size-1 previous token ids (carried in token_history by the
caller). Norms are grouped RMS (rms per 2560-stream, zero-init weight applied as 1 + w).

DeepSeek-V4.1's Engram layers are the same gate without the conv (conv_kernel_size 0): one
projection of the n-gram rows gives the keys and the value together (kv_proj_key), the norms
carry plain weights, and the ids are hashed through a token map that folds tokens normalizing
alike (" The", "the", "THE") onto one id, with a pad id in place of the eos marker.

Hy4's Engram layers are conv-less too, with separate key and value projections. Each looked-up
row is normalized with its hash head's weight first (head_norm_keys), the value is normalized
and scaled (value_norm_key), and every stream adds a learned multiple of that value next to the
gated one (branch_scale_keys):  delta[h] = (gate[h] + branch[h]) * value.
"""


class PLELayerState:
    """
    Per-slot recurrent state for one PLE layer, following the ShortConvLayerState conventions:
    the live state occupies the leading window columns, history forwards (speculative decoding)
    write right-aligned trailing columns, and rewind restores the window from them. Two tensors:
    the dilated-conv state (trailing normed gated values) and the carried token-id context for
    the n-gram hashing (eos-filled at sequence start).
    """

    # The window shifts in place, so only the tokens a pass parked in its trailing history columns
    # can be undone. A job-level state sharing this cache with position-derived layer states (V4.1
    # on the DSA cache) must not offer in-place rollback beyond them -- see DSV4State
    rollback_needs_history = True

    def __init__(
        self,
        module: PLELayer,
        max_batch_size: int,
        max_history: int,
        cache_id: int,
    ):
        self.module = module
        self.win = module.conv_state_len
        self.ctx = module.ple_embedding.context_len
        hc_hidden = module.hc_mult * module.hidden_size
        self.conv_state = torch.empty(
            (max_batch_size, hc_hidden, self.win + max_history),
            dtype = torch.half,
            device = "meta",
        )
        self.id_state = torch.empty(
            (max_batch_size, self.ctx + max_history),
            dtype = torch.long,
            device = "meta",
        )
        self.device = None
        self.max_history = max_history
        self.max_batch_size = max_batch_size
        self.cache_id = cache_id

    def get_checkpoint_size(self):
        return self.conv_state.shape[1] * self.win * 2 + self.ctx * 8

    def storage_size(self):
        return sum(t.numel() * t.element_size() for t in (self.conv_state, self.id_state))

    def alloc(self, device):
        self.conv_state = torch.zeros_like(self.conv_state, device = device)
        # The carried token-id context stays on the CPU: the n-gram hashing runs host-side on
        # the (pinned) input ids, so the id history must never round-trip through the device
        self.id_state = torch.full_like(self.id_state, self.module.ple_embedding.eos_token_id,
                                        device = "cpu")
        self.device = device

    def free(self):
        self.conv_state = torch.empty_like(self.conv_state, device = "meta")
        self.id_state = torch.empty_like(self.id_state, device = "meta")
        self.device = None

    def clear(self, idx: int):
        if self.device is not None:
            self.conv_state[idx].zero_()
            self.id_state[idx].fill_(self.module.ple_embedding.eos_token_id)

    def get_state_tensors(self):
        return self.conv_state, self.id_state

    def rewind(self, slot: int, last_history: int, num_tokens: int):
        assert num_tokens <= last_history
        if last_history > 0:
            p = self.conv_state.shape[-1] - num_tokens
            temp = self.conv_state[slot, :, p - self.win : p].clone()
            self.conv_state[slot, :, :self.win].copy_(temp)
            p = self.id_state.shape[-1] - num_tokens
            temp = self.id_state[slot, p - self.ctx : p].clone()
            self.id_state[slot, :self.ctx].copy_(temp)

    def stash(self, slot, position: int = 0):
        return (host_copy(self.conv_state[slot, :, :self.win]), host_copy(self.id_state[slot, :self.ctx]))

    def unstash(self, slot, stashed, position: int = 0):
        self.conv_state[slot, :, :self.win].copy_(stashed[0])
        self.id_state[slot, :self.ctx].copy_(stashed[1])

    def tp_export(self, plan):
        return {
            "cls": PLELayerState,
            "args": {
                "cache_id": self.cache_id,
                "max_history": self.max_history,
                "max_batch_size": self.max_batch_size,
            }
        }


# Prefill row slab for the fused stream pass (see forward_streams); 0 runs the chunk whole
_ple_sub_range = int(os.environ.get("EXL3_PLE_SUB_CHUNK", "1024"))
_ple_conv_sub_range = int(os.environ.get("EXL3_PLE_SUB_CHUNK", "256" if ROCM else "512"))
_ple_decode_fast = os.environ.get("EXL3_PLE_FAST", "1") != "0"


class PLELayer(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int,
        hidden_size: int,
        hc_mult: int,
        ple_embed_dim: int,
        ngram_size: int,
        heads_per_ngram: int,
        eos_token_id: int,
        conv_kernel_size: int,
        rms_norm_eps: float,
        qmap: str | None = None,
        stream_from_disk: bool | None = None,
        out_dtype: torch.dtype | None = None,
        mm_token_id: int | None = None,
        mm_gate_off: bool = False,
        submodules: dict | None = None,
        stub: bool = False,
        ngram_key: str | None = None,
        kv_proj_key: str | None = None,
        norm_keys: tuple[str, str, str] = ("norm_key", "norm_query", "norm_conv"),
        norm_constant_bias: float = 1.0,
        norm_weight_suffix: bool = True,
        token_map: torch.Tensor | None = None,
        hash_params: tuple | None = None,
        key_proj_alt: list[str] | None = None,
        norm_alt_keys: tuple | None = None,
        head_norm_keys: list[str] | None = None,
        value_norm_key: str | None = None,
        branch_scale_keys: list[str] | None = None,
        off_token_id: int | None = None,
        ngram_segment: bool = True,
        ngram_fp8_rows: bool = False,
        stateless: bool = False,
        token_map_key: str | None = None,
    ):
        """
        ngram_key: the n-gram table's key (default {key}.ple_embedding.ngram_embedding). kv_proj_key: one
        projection {key}.{kv_proj_key} of the rows to [hc_mult keys | value] in place of key_proj/value_proj.
        norm_keys: the key/query/conv norm tensor keys under {key}, applied as (norm_constant_bias + w),
        with or without a .weight suffix. token_map: (vocab) long CPU, applied to the ids before hashing. hash_params: the
        (head_vocab_sizes, layer_multipliers) the table was built with, when the checkpoint does not
        carry them. conv_kernel_size 0: no conv, no conv state.
        key_proj_alt: full keys of per-stream key projections to load as one. norm_alt_keys: per-stream
        weight tensors (full keys) of the key and the query norm, stacked at load. head_norm_keys: one
        weight tensor per hash head (full keys) for a norm over each looked-up row. value_norm_key: weight
        of a norm over the projected value. branch_scale_keys: per-stream (hidden) vectors, see above.
        off_token_id: rows holding this token take no update. ngram_segment / ngram_fp8_rows: see
        NGramEmbedding. stateless: no recurrent state; the ids before the input come with the forward
        (params["prev_ids"]), for conv-less layers in models that keep no other recurrent state.
        token_map_key: the checkpoint tensor {key}.{token_map_key} the token map came from, carried into
        a converted model
        """
        super().__init__(config = config, key = key, qmap = None)
        self.hidden_size = hidden_size
        self.ple_embed_dim = ple_embed_dim
        self.ngram_size = ngram_size
        self.heads_per_ngram = heads_per_ngram
        self.eos_token_id = eos_token_id
        self.rms_norm_eps = rms_norm_eps
        self.hc_mult = hc_mult
        self.mm_token_id = mm_token_id
        # Image rows take no update (the reference Engram shuts its gate inside an image span)
        self.mm_gate_off = mm_gate_off
        self.conv_kernel_size = conv_kernel_size
        self.conv_dilation = ngram_size
        self.conv_state_len = max(conv_kernel_size - 1, 0) * self.conv_dilation
        self.gate_scale = 1.0 / math.sqrt(hidden_size)
        self.out_dtype = out_dtype
        self.kv_proj_key = kv_proj_key
        self.norm_keys = tuple(norm_keys)
        self.norm_constant_bias = norm_constant_bias
        self.norm_weight_suffix = norm_weight_suffix
        self.token_map = token_map
        self.hash_params = hash_params
        self.ngram_key = ngram_key or f"{key}.ple_embedding.ngram_embedding"
        self.key_proj_alt = key_proj_alt
        self.norm_alt_keys = norm_alt_keys
        self.head_norm_keys = head_norm_keys
        self.value_norm_key = value_norm_key
        self.branch_scale_keys = branch_scale_keys
        self.off_token_id = off_token_id
        self.ngram_segment = ngram_segment
        self.ngram_fp8_rows = ngram_fp8_rows
        self.stateless = stateless
        self.token_map_key = token_map_key
        assert not stateless or not conv_kernel_size, "a stateless PLE layer cannot carry conv state"
        self.branch_scales = None
        hc_hidden = hc_mult * hidden_size

        # TP rank that does not own the layer (allocation max_devices = 1): no submodules, no
        # recurrent state, no prefetch; its forward only receives the owner's output. Like the
        # head-less attention stubs it must not carry the recurrent_cache cap, or the worker
        # would register it as a cache module
        self.stub = stub
        self.tp_owner = None
        if stub:
            self.ple_embedding = self.key_proj = self.value_proj = self.kv_proj = None
            self.norm_key = self.norm_query = self.norm_conv = self.head_norm = self.value_norm = None
            self.layer_idx = layer_idx
            self.layer_state_cls = PLELayerState
            self.recurrent_layers = []
            self.tp_recurrent_lookup = {}
            self.conv_w = None
            self._dec_key_buf = None
            self._dec_val_buf = None
            self._dec_history = None
            return

        # In a TP worker the submodules arrive prebuilt (imported from the parent process)
        def _sub(name, factory):
            m = submodules[name] if submodules is not None else factory()
            self.register_submodule(m)
            return m

        self.ple_embedding = _sub("ple_embedding", lambda: NGramEmbedding(
            config = config,
            key = self.ngram_key,
            ngram_size = ngram_size,
            heads_per_ngram = heads_per_ngram,
            ple_embed_dim = ple_embed_dim,
            eos_token_id = eos_token_id,
            stream_from_disk = stream_from_disk,
            head_vocab_sizes = hash_params[0] if hash_params else None,
            layer_multipliers = hash_params[1] if hash_params else None,
            segment = ngram_segment,
            fp8_rows = ngram_fp8_rows,
        ))
        if kv_proj_key is not None:
            self.key_proj = self.value_proj = None
            self.kv_proj = _sub("kv_proj", lambda: Linear(
                config = config,
                key = f"{key}.{kv_proj_key}",
                in_features = ple_embed_dim,
                out_features = hc_hidden + hidden_size,
                qmap = qmap,
                out_dtype = torch.half,
            ))
        else:
            self.kv_proj = None
            self.key_proj = _sub("key_proj", lambda: Linear(
                config = config,
                key = f"{key}.key_proj",
                alt_key = key_proj_alt,
                in_features = ple_embed_dim,
                out_features = hc_hidden,
                qmap = qmap,
                out_dtype = torch.half,
            ))
            self.value_proj = _sub("value_proj", lambda: Linear(
                config = config,
                key = f"{key}.value_proj",
                in_features = ple_embed_dim,
                out_features = hidden_size,
                qmap = qmap,
                out_dtype = torch.half,
            ))
        # Grouped RMS norms over the stream stack (weight is hc_mult rows of hidden channels,
        # zero-init, applied as 1 + w; or plain weights)
        def norm(name, alt = None):
            return RMSNorm(config, f"{key}.{name}", rms_norm_eps, constant_bias = norm_constant_bias,
                           groups = hc_mult, tensor_weight_suffix = norm_weight_suffix, alt_keys = alt)
        self.norm_key = _sub("norm_key", lambda: norm(self.norm_keys[0], norm_alt_keys[0] if norm_alt_keys else None))
        self.norm_query = _sub("norm_query", lambda: norm(self.norm_keys[1], norm_alt_keys[1] if norm_alt_keys else None))
        self.norm_conv = _sub("norm_conv", lambda: norm(self.norm_keys[2])) if conv_kernel_size else None
        # Per-row norm of the looked-up embeddings, one weight row per hash head
        self.head_norm = _sub("head_norm", lambda: RMSNorm(
            config, f"{key}.head_norm", rms_norm_eps, groups = self.ple_embedding.num_heads,
            alt_keys = head_norm_keys, out_dtype = torch.half,
        )) if head_norm_keys else None
        self.value_norm = _sub("value_norm", lambda: RMSNorm(
            config, f"{key}.{value_norm_key}", rms_norm_eps, tensor_weight_suffix = False, out_dtype = torch.half,
        )) if value_norm_key else None

        # Recurrent state registration: negative layer_idx keeps the state key distinct from the
        # decoder block that shares this layer index in the cache's recurrent-layer map
        assert layer_idx < 0
        self.layer_idx = layer_idx
        self.caps.update({"prefetch_ids": True} if stateless else {"recurrent_cache": True, "prefetch_ids": True})
        self.layer_state_cls = PLELayerState
        self.recurrent_layers = []
        self.tp_recurrent_lookup = {}

        self.conv_w = None
        self._dec_key_buf = None
        self._dec_val_buf = None
        self._dec_history = None
        self._lora_epoch = -1
        self._lora_any = False

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        for rl in self.recurrent_layers:
            rl.alloc(device)
        if self.conv_kernel_size:
            self.conv_w = self.config.stc.get_tensor(f"{self.key}.conv1d.weight", device,
                                                     float2half = True, no_defer = True).contiguous()
        if self.branch_scale_keys:
            stc = self.config.stc
            name = f"{self.key}.branch_scales"
            if stc.has_tensor(name):
                self.branch_scales = stc.get_tensor(name, device, no_defer = True, allow_bf16 = True).float().contiguous()
            else:
                self.branch_scales = torch.stack([
                    stc.get_tensor(k, device, no_defer = True, allow_bf16 = True).float() for k in self.branch_scale_keys
                ]).contiguous()

    @override
    def unload(self):
        for rl in self.recurrent_layers:
            rl.free()
        super().unload()
        self.conv_w = None
        self._dec_key_buf = None
        self._dec_val_buf = None
        self._dec_history = None
        self._lora_epoch = -1
        self._lora_any = False
        self.branch_scales = None

    @override
    def get_tensors(self):
        t = {}
        if self.conv_kernel_size:
            t[f"{self.key}.conv1d.weight"] = self.conv_w.contiguous()
        if self.branch_scales is not None:
            t[f"{self.key}.branch_scales"] = self.branch_scales.half().contiguous()
        if self.token_map_key is not None and self.token_map is not None:
            t[f"{self.key}.{self.token_map_key}"] = self.token_map.int().contiguous()
        return t

    @override
    def weights_numel(self):
        # Everything this module contributes to the converted shards: the (fp16) projections,
        # the three grouped norm weights and the conv kernel — but NOT the n-gram embedding,
        # whose table lives out-of-line in ngram_embedding.safetensors and accounts for itself.
        # Shape-derived, since conversion reads the count after unload()
        hc_hidden = self.hc_mult * self.hidden_size
        n = sum(m.weights_numel() for m in self._projections()) + 2 * hc_hidden
        if self.conv_kernel_size:
            n += hc_hidden + hc_hidden * self.conv_kernel_size
        if self.head_norm_keys:
            n += self.ple_embed_dim
        if self.value_norm_key:
            n += self.hidden_size
        if self.branch_scale_keys:
            n += hc_hidden
        return n

    def _projections(self):
        return [m for m in (self.kv_proj, self.key_proj, self.value_proj) if m is not None]

    @override
    def optimizer_targets(self):
        return sum((m.optimizer_targets() for m in self._projections()), [])

    # Tensor-parallel: the layer adds to the replicated residual stream stack from the token ids
    # alone, so nothing in it splits. It runs whole on ONE rank (allocation max_devices = 1)
    # which broadcasts its updated stream stack; the other ranks hold stubs that receive it. That
    # keeps the stack bit-identical across ranks (the layer's fp16 projections are cuBLAS
    # matmuls whose kernel choice, and so rounding, depends on the device), and the n-gram hash
    # and disk gather run once instead of once per rank. The recurrent state lives on the
    # owner only
    _tp_submodules = ("ple_embedding", "key_proj", "value_proj", "kv_proj", "norm_key", "norm_query", "norm_conv",
                      "head_norm", "value_norm")

    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        stc = self.config.stc
        storage = sum(m.storage_size() for m in self._projections())
        for n in ("norm_key", "norm_query", "norm_conv"):
            if getattr(self, n) is not None:
                storage += sum(stc.get_tensor_sizes(getattr(self, n).key))
        if self.conv_kernel_size:
            storage += sum(stc.get_tensor_sizes(f"{self.key}.conv1d"))
        for rl in self.recurrent_layers:
            storage += rl.storage_size()
        hc_hidden = self.hc_mult * self.hidden_size
        overhead = (2 * hc_hidden * torch.float.itemsize + hc_hidden * torch.half.itemsize
                    + self.ple_embed_dim * torch.half.itemsize)
        return [TPAllocation(
            key = self.key,
            channel_width = 1,
            channel_unit = "layer",
            storage_to_split = storage,
            overhead_to_split = overhead,
            channels_to_split = 1,
            max_devices = 1,
        )]

    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."
        return {
            "cls": PLELayer,
            "kwargs": {
                "key": self.key,
                "layer_idx": self.layer_idx,
                "hidden_size": self.hidden_size,
                "hc_mult": self.hc_mult,
                "ple_embed_dim": self.ple_embed_dim,
                "ngram_size": self.ngram_size,
                "heads_per_ngram": self.heads_per_ngram,
                "eos_token_id": self.eos_token_id,
                "conv_kernel_size": self.conv_kernel_size,
                "rms_norm_eps": self.rms_norm_eps,
                "out_dtype": self.out_dtype,
                "mm_token_id": self.mm_token_id,
                "mm_gate_off": self.mm_gate_off,
                "ngram_key": self.ngram_key,
                "kv_proj_key": self.kv_proj_key,
                "norm_keys": self.norm_keys,
                "norm_constant_bias": self.norm_constant_bias,
                "norm_weight_suffix": self.norm_weight_suffix,
                "hash_params": self.hash_params,
                "off_token_id": self.off_token_id,
                "ngram_segment": self.ngram_segment,
                "ngram_fp8_rows": self.ngram_fp8_rows,
                "stateless": self.stateless,
                "head_norm_keys": self.head_norm_keys,
                "value_norm_key": self.value_norm_key,
                "branch_scale_keys": self.branch_scale_keys,
            },
            **{n: getattr(self, n).tp_export(plan, producer) for n in self._tp_submodules if getattr(self, n) is not None},
            "token_map": producer.send(self.token_map) if self.token_map is not None else None,
            "conv_w": producer.send(self.conv_w) if self.conv_w is not None else None,
            "branch_scales": producer.send(self.branch_scales) if self.branch_scales is not None else None,
            "recurrent_layers": [rl.tp_export(plan) for rl in self.recurrent_layers],
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        device = local_context["device"]
        key = exported["kwargs"]["key"]
        first, last, unit = plan[key]
        assert unit == "layer" and last - first in (0, 1), \
            "PLE layers run whole on one device (allocation max_devices = 1)"
        if last == first:
            module = PLELayer(config = None, **exported["kwargs"], stub = True)
            module.device = device
            module.tp_owner = module.tp_single_owner(local_context, key)
            if exported.get("branch_scales") is not None:
                module.branch_scales = consumer.recv(exported["branch_scales"], cuda = True).contiguous()
                torch.cuda.synchronize()
            return module
        subs = {n: exported[n]["cls"].tp_import(local_context, exported[n], plan)
                for n in PLELayer._tp_submodules if exported.get(n) is not None}
        token_map = consumer.recv(exported["token_map"], cuda = False) if exported.get("token_map") is not None else None
        module = PLELayer(config = None, **exported["kwargs"], submodules = subs, token_map = token_map)
        module.device = device
        module.tp_owner = module.tp_single_owner(local_context, key)
        module.conv_w = consumer.recv(exported["conv_w"], cuda = True).contiguous() if exported.get("conv_w") is not None else None
        if exported.get("branch_scales") is not None:
            module.branch_scales = consumer.recv(exported["branch_scales"], cuda = True).contiguous()
        for rl in exported["recurrent_layers"]:
            rli = rl["cls"](module, **rl["args"])
            rli.alloc(device)
            module.recurrent_layers.append(rli)
            module.tp_recurrent_lookup.setdefault(rl["args"]["cache_id"], []).append(rli)
        torch.cuda.synchronize()
        return module

    def _short_conv(self, x: torch.Tensor, conv_state: torch.Tensor | None):
        """
        x: (bsz, seq, hc_hidden) normed gated values. conv_state: (bsz, hc_hidden,
        conv_state_len) trailing positions from the previous chunk, or None at sequence start.
        Returns (silu(conv(x)) (bsz, seq, hc_hidden), the full padded column stream
        (bsz, hc_hidden, conv_state_len + seq) — its trailing conv_state_len columns are the
        next chunk's conv state; the full stream supports history writes for rewind).
        """
        bsz, seq, ch = x.shape
        xt = x.transpose(1, 2)                                       # (bsz, ch, seq)
        if conv_state is None:
            conv_state = xt.new_zeros((bsz, ch, self.conv_state_len))
        xt = torch.cat((conv_state.to(xt.dtype), xt), dim = -1)      # (bsz, ch, state + seq)
        y = F.conv1d(xt, self.conv_w, groups = ch, dilation = self.conv_dilation)
        return F.silu(y).transpose(1, 2), xt

    def forward_streams(
        self,
        streams: torch.Tensor,
        token_history: torch.Tensor,
        params: dict,
        conv_state: torch.Tensor | None = None,
    ):
        """
        streams: (bsz, seq, hc_mult, hidden) fp32 residual stack;
        token_history: (bsz, (ngram_size - 1) + seq) token ids (eos-padded at sequence start).
        Returns (delta (bsz, seq, hc_mult, hidden) fp32 to add to the streams, or None when the
        fast path has already added it into `streams` in place; full conv column
        stream — see _short_conv). The layer sits at the front of the forward pass and was
        host-bound issued op-by-op from python; the whole sequence runs as one ext call
        (ple_forward_streams), with the op-by-op form kept below as the reference.
        """
        bsz, seq = streams.shape[:2]
        H, D = self.hc_mult, self.hidden_size
        emb = self.ple_embedding.forward(token_history, params)               # (bsz, seq, ple_dim)
        if self.head_norm is not None:
            heads = self.ple_embedding.num_heads
            emb = self.head_norm.forward(emb.view(bsz, seq, heads, -1), params, out_dtype = torch.half).flatten(-2)
        # The fused ext paths read the projection weights directly, so while a runtime LoRA is
        # attached to key_proj / value_proj / kv_proj, take the op-by-op reference whose
        # Linear.forward applies it (epoch-cached)
        if self._lora_epoch != lora_epoch.value:
            self._lora_epoch = lora_epoch.value
            self._lora_any = has_runtime_lora(self.key_proj, self.value_proj, self.kv_proj)
        adapted = self._lora_any and params.get("use_lora", True)
        if self.key_proj is not None and self.conv_kernel_size and not adapted \
                and self.key_proj.quant_type == "fp16" and self.value_proj.quant_type == "fp16" \
                and streams.dtype == torch.float and streams.is_contiguous() \
                and self.key_proj.inner.bias is None and self.value_proj.inner.bias is None:
            emb = emb.contiguous()
            # Row slabs: the ext call keeps six or so full-width fp32/fp16 working tensors of
            # the (rows, hc_mult, hidden) stack. Everything but the dilated conv is per row,
            # and the conv only needs its state columns from the previous slab, so slabs carry
            # the conv state. Each slab's delta is added into the streams in place (the block
            # residual adds are in place too; the caller owns the stream and nothing else
            # refers to it), so neither a full-width delta nor a full-width sum exists. The
            # returned conv stream is the last slab's: its trailing columns are all the caller
            # keeps (state and history writes)
            sub = _ple_conv_sub_range if _ple_conv_sub_range > 0 else seq
            slabs = [(0, seq)] if bsz > 1 or seq <= sub else [(t0, min(t0 + sub, seq)) for t0 in range(0, seq, sub)]
            cs = conv_state.contiguous() if conv_state is not None else None
            delta = None
            for t0, t1 in slabs:
                if delta is None or delta.shape[1] != t1 - t0:
                    delta = torch.empty((bsz, t1 - t0, H, D), dtype = torch.float, device = streams.device)
                conv_stream = torch.empty((bsz, H * D, self.conv_state_len + (t1 - t0)),
                                          dtype = torch.half, device = streams.device)
                ext.ple_forward_streams(
                    streams[:, t0:t1], emb[:, t0:t1],
                    self.key_proj.inner.staged_weight(), self.value_proj.inner.staged_weight(),
                    self.norm_key.weight.data, self.norm_query.weight.data,
                    self.norm_conv.weight.data, self.conv_w,
                    cs,
                    self.norm_key.rms_norm_eps, self.gate_scale, self.conv_dilation,
                    delta, conv_stream,
                )
                keep = params.get("ple_keep_rows")
                if keep is not None:
                    delta.mul_(keep[:, t0:t1, None, None])
                streams[:, t0:t1].add_(delta)
                if len(slabs) > 1:
                    cs = conv_stream[:, :, -self.conv_state_len:].contiguous()
            return None, conv_stream
        if self.kv_proj is not None and not self.conv_kernel_size and not adapted \
                and self.kv_proj.quant_type == "fp16" and self.kv_proj.inner.bias is None \
                and streams.dtype == torch.float and streams.is_contiguous():
            # Conv-less, one fused projection (DeepSeek-V4.1 Engram): the ext call runs the whole gate and
            # the delta is added into the streams in place, slab by slab as above
            emb = emb.contiguous()
            sub = _ple_sub_range if _ple_sub_range > 0 else seq
            slabs = [(0, seq)] if bsz > 1 or seq <= sub else [(t0, min(t0 + sub, seq)) for t0 in range(0, seq, sub)]
            delta = None
            for t0, t1 in slabs:
                if delta is None or delta.shape[1] != t1 - t0:
                    delta = torch.empty((bsz, t1 - t0, H, D), dtype = torch.float, device = streams.device)
                ext.ple_forward_streams_fused(
                    streams[:, t0:t1], emb[:, t0:t1], self.kv_proj.inner.staged_weight(),
                    self.norm_key.weight.data, self.norm_query.weight.data,
                    self.norm_key.rms_norm_eps, self.norm_key.constant_bias, self.gate_scale, delta,
                )
                keep = params.get("ple_keep_rows")
                if keep is not None:
                    delta.mul_(keep[:, t0:t1, None, None])
                streams[:, t0:t1].add_(delta)
            return None, None
        return self.forward_streams_reference(streams, emb, params, conv_state)

    def _use_tp_compact(self, x: torch.Tensor, params: dict) -> bool:
        return (
            self.tp_owner is not None
            and not self.conv_kernel_size
            and self.hc_mult > 1
            and x.dtype == torch.float
            and x.shape[0] * x.shape[1] >= 64
            and params.get("backend") is not None
            and not params.get("tp_warmup")
        )

    def _compute_gate_value(self, streams: torch.Tensor, token_history: torch.Tensor, params: dict):
        """Compute (gate_s (bsz, seq, H) fp32, value (bsz, seq, D) fp16) for conv-less PLE.
        Pre-activates gate_s = sigmoid(signed_sqrt(dot * gate_scale)) on the owner so every TP
        rank reconstructs the stream update using only IEEE-754 exact fp32 mul/add (no SFU
        transcendentals, keeping heterogeneous GPU ranks bit-identical)."""
        bsz, seq = streams.shape[:2]
        H, D = self.hc_mult, self.hidden_size
        emb = self.ple_embedding.forward(token_history, params)
        if self.head_norm is not None:
            heads = self.ple_embedding.num_heads
            emb = self.head_norm.forward(emb.view(bsz, seq, heads, -1), params, out_dtype = torch.half).flatten(-2)
        if self.kv_proj is not None:
            kv = self.kv_proj.forward(emb, params)
            key, value = kv[..., :H * D].view(bsz, seq, H, D), kv[..., H * D:].contiguous()
        else:
            key = self.key_proj.forward(emb, params).view(bsz, seq, H, D)
            value = self.value_proj.forward(emb, params)
        if self.value_norm is not None:
            value = self.value_norm.forward(value, params, out_dtype = torch.half)
        key = self.norm_key.forward(key, params, out_dtype = torch.float)
        query = self.norm_query.forward(streams, params, out_dtype = torch.float)
        gate = torch.bmm(query.view(-1, 1, D), key.reshape(-1, D, 1)).view(bsz, seq, H)
        g = gate * self.gate_scale
        gate_s = torch.sigmoid(torch.sign(g) * torch.sqrt(torch.clamp(g.abs(), min = 1e-6)))
        return gate_s, value

    def _apply_gate_to_streams(self, streams: torch.Tensor, gate_s: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        v = value.float().unsqueeze(2)
        gated = gate_s.unsqueeze(-1) * v
        if self.branch_scales is not None:
            gated.addcmul_(self.branch_scales, v)
        gated.add_(streams)
        return gated

    def forward_streams_reference(self, streams, emb, params, conv_state = None):
        """Op-by-op form of forward_streams (torch + individual ext kernels)."""
        bsz, seq = streams.shape[:2]
        H, D = self.hc_mult, self.hidden_size
        if self.kv_proj is not None:
            kv = self.kv_proj.forward(emb, params)
            key, value = kv[..., :H * D].view(bsz, seq, H, D), kv[..., H * D:].contiguous()
        else:
            key = self.key_proj.forward(emb, params).view(bsz, seq, H, D)
            value = self.value_proj.forward(emb, params)                      # (bsz, seq, hidden) fp16
        if self.value_norm is not None:
            value = self.value_norm.forward(value, params, out_dtype = torch.half)
        key = self.norm_key.forward(key, params, out_dtype = torch.float)
        query = self.norm_query.forward(streams, params, out_dtype = torch.float)
        # per-stream key/query dots as a batched (1, D) x (D, 1) matmul, then the fused gate
        # kernel: gated = sigmoid(signed_sqrt(dot * scale)) * value broadcast over streams
        gate = torch.bmm(query.view(-1, 1, D), key.reshape(-1, D, 1)).view(bsz, seq, H)
        gated = torch.empty((bsz, seq, H, D), dtype = torch.float, device = value.device)
        ext.ple_gate(gate, value, gated, self.gate_scale)
        if self.branch_scales is not None:
            gated.addcmul_(self.branch_scales, value.float().unsqueeze(2))
        if not self.conv_kernel_size:
            return gated, None
        normed = self.norm_conv.forward(gated, params, out_dtype = torch.half).flatten(-2)
        conv_out, conv_stream = self._short_conv(normed, conv_state)
        delta = gated + conv_out.view(bsz, seq, H, D)
        return delta, conv_stream

    def _prepare_ids(self, ids: torch.Tensor) -> torch.Tensor:
        # the hashing runs host-side; in the hot path the generator's ids are already CPU
        ids = ids.to("cpu", torch.int64)
        if self.mm_token_id is not None and int(ids.max()) >= FIRST_MM_EMBEDDING_INDEX:
            # multimodal spans carry embedding alias ids; the reference hashes the literal
            # placeholder token there, so substitute it (the carried id context then matches
            # what HF's would hold as well)
            ids = ids.clone()
            ids[ids >= FIRST_MM_EMBEDDING_INDEX] = self.mm_token_id
        if self.token_map is not None:
            ids = self.token_map[ids]
        return ids

    def _history(self, ids: torch.Tensor) -> torch.Tensor:
        """(bsz, ctx + seq) hashing history at the start of a sequence: eos-padded context."""
        pad = ids.new_full((ids.shape[0], self.ple_embedding.context_len), self.ple_embedding.eos_token_id)
        return torch.cat((pad, ids), dim = 1)

    def _state_history(self, ids: torch.Tensor, params: dict):
        """History for a forward with recurrent states in params: the carried context comes from
        the state slots. Returns (history, layer state, slots), or (history, None, None) for a
        stateless forward at position 0."""
        if self.stateless:
            # The caller hands over the raw ids before the input (up to the context length, -1 where the
            # sequence has none); mapped like the input, missing ones read as the pad id
            prev = params.get("prev_ids")
            if prev is None:
                seqlens = params.get("cache_seqlens")
                assert params.get("position", 0) == 0 and (seqlens is None or not bool(seqlens.any())), \
                    "PLELayer requires prev_ids for forwards past position 0"
                return self._history(ids), None, None
            ctx = self.ple_embedding.context_len
            prev = prev.to("cpu", torch.int64)[:, -ctx:]
            assert prev.shape[0] == ids.shape[0]
            if prev.shape[1] < ctx:
                prev = torch.nn.functional.pad(prev, (ctx - prev.shape[1], 0), value = -1)
            mapped = self._prepare_ids(prev.clamp_min(0))
            mapped = torch.where(prev < 0, mapped.new_full((), self.ple_embedding.eos_token_id), mapped)
            return torch.cat((mapped, ids), dim = 1), None, None
        rsg = params.get("recurrent_states")
        if rsg:
            layer_instance = (self.layer_idx, params.get("layer_instance", 0))
            if getattr(rsg[0], "exported", False):
                # TP worker: the state handle names the cache by id
                rsl = self.tp_recurrent_lookup[rsg[0].cache][layer_instance[1]]
            else:
                rsl = rsg[0].cache.get_recurrent_layer(layer_instance)
            _, id_state = rsl.get_state_tensors()
            # Models whose other layers address their states through the state objects (DSV4) carry no
            # recurrent_slots tensor; the slots come from the states themselves
            if "recurrent_slots" in params:
                slots = get_for_device(params, "recurrent_slots", "cpu").tolist()
            else:
                slots = [rs.slot for rs in rsg[:ids.shape[0]]]
            assert len(slots) == ids.shape[0]
            ctx = self.ple_embedding.context_len
            prev_ids = torch.stack([id_state[s, :ctx] for s in slots])
            return torch.cat((prev_ids, ids), dim = 1), rsl, slots
        assert params.get("position", 0) == 0, \
            "PLELayer requires recurrent states for forwards past position 0"
        return self._history(ids), None, None

    def _prepare_ids_scalar(self, tok: int) -> int:
        if self.mm_token_id is not None and tok >= FIRST_MM_EMBEDDING_INDEX:
            tok = self.mm_token_id
        if self.token_map is not None:
            tok = int(self.token_map[tok])
        return tok

    def _build_decode_history(self, raw_toks: list[int], params: dict):
        """Zero-allocation (1, ctx + seq) CPU history builder for small-seq decode (seq <= 8)."""
        ctx = self.ple_embedding.context_len
        seq = len(raw_toks)
        need = ctx + seq
        if self._dec_history is None or self._dec_history.shape[1] < need:
            self._dec_history = torch.empty((1, max(need, ctx + 8)), dtype = torch.int64)
        hist = self._dec_history[:, :need]
        rsg = params.get("recurrent_states")
        if rsg:
            layer_instance = (self.layer_idx, params.get("layer_instance", 0))
            if getattr(rsg[0], "exported", False):
                rsl = self.tp_recurrent_lookup[rsg[0].cache][layer_instance[1]]
            else:
                rsl = rsg[0].cache.get_recurrent_layer(layer_instance)
            _, id_state = rsl.get_state_tensors()
            if "recurrent_slots" in params:
                slot = int(get_for_device(params, "recurrent_slots", "cpu").item())
            else:
                slot = rsg[0].slot
            hist[0, :ctx].copy_(id_state[slot, :ctx])
            for i, rt in enumerate(raw_toks):
                hist[0, ctx + i] = self._prepare_ids_scalar(rt)
            return hist, rsl, slot
        if params.get("position", 0) != 0:
            return None, None, None
        hist[0, :ctx].fill_(self.ple_embedding.eos_token_id)
        for i, rt in enumerate(raw_toks):
            hist[0, ctx + i] = self._prepare_ids_scalar(rt)
        return hist, None, None

    def _can_decode_fast(self, x: torch.Tensor) -> bool:
        if not _ple_decode_fast or self.head_norm is not None or self.value_norm is not None \
                or self.branch_scales is not None or x.dtype != torch.float or not x.is_contiguous() \
                or self.hidden_size % 4 != 0:
            return False
        if self.key_proj is not None and self.conv_kernel_size:
            return (
                self.key_proj.quant_type == "fp16" and self.value_proj.quant_type == "fp16"
                and self.key_proj.inner.bias is None and self.value_proj.inner.bias is None
                and self.norm_key.weight.dtype == self.norm_query.weight.dtype
                and self.norm_key.weight.dtype == self.norm_conv.weight.dtype
            )
        if self.kv_proj is not None and not self.conv_kernel_size:
            return (
                self.kv_proj.quant_type == "fp16" and self.kv_proj.inner.bias is None
                and self.norm_key.weight.dtype == self.norm_query.weight.dtype
            )
        return False

    def prefetch(self, input_ids: torch.Tensor, params: dict):
        """
        Called by the model before its first layers are issued: stage the n-gram rows for the
        coming forward over input_ids on a worker thread (NGramEmbedding.prefetch), with the
        carried id context read from the recurrent state slots the forward will use. The gather
        then overlaps block 0. A history that doesn't match what forward() then builds is simply
        not used, so this can only affect timing, never results.
        """
        if input_ids.dim() == 2:
            n = input_ids.shape[0] * input_ids.shape[1]
            if n < PREFETCH_MIN_TOKENS:
                tbl = self.ple_embedding.table
                if tbl is None or not tbl.on_disk or tbl._decode_warm_streak >= 4:
                    return
                if _ple_decode_fast and input_ids.shape[0] == 1 and input_ids.shape[1] == 1 and not self.stateless:
                    history, _, _ = self._build_decode_history([int(input_ids.item())], params)
                    if history is not None:
                        self.ple_embedding.prefetch_decode(history)
                    return
                # Multi-token decode (speculative verification, batched rows): the same async C++
                # gather, so cold rows load while the first blocks run instead of stalling the
                # host (and with it the GPU) inline at this layer
                history, _, _ = self._state_history(self._prepare_ids(input_ids), params)
                self.ple_embedding.prefetch_decode(history)
                return
        history, _, _ = self._state_history(self._prepare_ids(input_ids), params)
        self.ple_embedding.prefetch(history)

    @override
    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        # A deferred mHC apply lands before its streams move to another device (as TransformerBlock)
        if "hc_pending" in params and x.device != self.device:
            hc_flush(params)
        return super().prepare_for_device(x, params)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        """
        Standalone-module form: x is the (bsz, seq, hc_mult, hidden) stream stack; token ids come
        from params["input_ids"] (put there by the Embedding module). With recurrent states in
        params, the carried token context and conv state make forwards incremental (same
        conventions as ShortConv: state window in [:, ..., :width], history writes right-aligned
        for rewind).
        """
        # TP rank without the layer: receive the owner's updated stack into a copy of the input
        # (a warmup pass runs without collectives and then merely misses this layer's delta)
        if self.stub:
            assert self.tp_owner is not None, "PLE stub without an owner"
            if self._use_tp_compact(x, params):
                hc_flush(params)
                bsz, seq = x.shape[:2]
                value = torch.empty((bsz, seq, self.hidden_size), dtype = torch.half, device = x.device)
                gate = torch.empty((bsz, seq, self.hc_mult), dtype = torch.float, device = x.device)
                backend = params["backend"]
                backend.broadcast(value, self.tp_owner)
                backend.broadcast(gate, self.tp_owner)
                return self._apply_gate_to_streams(x, gate, value)
            out = x.clone()
            self.tp_collect(params["backend"], out, False)
            return out
        # A deferred mHC apply on the incoming streams lands first
        hc_flush(params)
        bsz, seq = x.shape[:2]
        ids = params.get("input_ids")
        if ids is None:
            # autosplit measuring forward: no token ids in params; a dummy history gives the
            # same memory profile (the real n-gram gather is a few hundred rows at most)
            ids = torch.zeros((bsz, seq), dtype = torch.long)
        params.pop("ple_keep_rows", None)
        save_history = params.get("recurrent_history", False)

        # Small-seq decode fast path (seq <= 8): avoids redundant _prepare_ids / _state_history allocations,
        # skips 5 separate conv_state GPU copies, and collapses all post-matmul ops + in-place
        # conv_state shift + in-place streams update into one CUDA kernel.
        if bsz == 1 and 1 <= seq <= 8 and not save_history and not self.stateless and self._can_decode_fast(x):
            raw_toks = [int(ids.item())] if seq == 1 else [int(v) for v in ids[0].tolist()]
            keep_flags = []
            for rt in raw_toks:
                ks = 1.0
                if self.mm_gate_off and self.mm_token_id is not None and rt >= FIRST_MM_EMBEDDING_INDEX:
                    ks = 0.0
                if self.off_token_id is not None and rt == self.off_token_id:
                    ks = 0.0
                keep_flags.append(ks)
            uniform_keep = all(ks == keep_flags[0] for ks in keep_flags)
            if uniform_keep:
                keep_scale = keep_flags[0]
                history, rsl, slot = self._build_decode_history(raw_toks, params)
                if history is not None:
                    win = self.conv_state_len
                    conv_state_slot = None
                    id_state = None
                    can_in_place_state = True
                    if rsl is not None:
                        conv_state, id_state = rsl.get_state_tensors()
                        if win:
                            if conv_state.device == x.device:
                                conv_state_slot = conv_state[slot]
                            else:
                                can_in_place_state = False
                    elif seq > 1 and win > 0:
                        can_in_place_state = False
                    if can_in_place_state:
                        emb = self.ple_embedding.forward(history, params)
                        if not emb.is_contiguous():
                            emb = emb.contiguous()
                        H, D = self.hc_mult, self.hidden_size
                        hc = H * D
                        if self._dec_key_buf is None or self._dec_key_buf.device != x.device or self._dec_key_buf.shape[0] < seq:
                            cap = max(seq, 8)
                            self._dec_key_buf = torch.empty((cap, hc), dtype = torch.half, device = x.device)
                            self._dec_val_buf = torch.empty((cap, D), dtype = torch.half, device = x.device)
                        key_buf = self._dec_key_buf[:seq]
                        val_buf = self._dec_val_buf[:seq]
                        if self.kv_proj is not None:
                            kv_w = self.kv_proj.inner.staged_weight()
                            key_w = kv_w.narrow(1, 0, hc)
                            value_w = kv_w.narrow(1, hc, D)
                            norm_conv_w = None
                            conv_w = None
                        else:
                            key_w = self.key_proj.inner.staged_weight()
                            value_w = self.value_proj.inner.staged_weight()
                            norm_conv_w = self.norm_conv.weight.data
                            conv_w = self.conv_w
                        ext.ple_forward_streams_decode(
                            x, emb, key_w, value_w,
                            self.norm_key.weight.data, self.norm_query.weight.data,
                            norm_conv_w, conv_w, conv_state_slot,
                            key_buf, val_buf,
                            self.norm_key.rms_norm_eps, self.norm_key.constant_bias,
                            self.gate_scale, self.conv_dilation, keep_scale,
                        )
                        if id_state is not None:
                            ctx = self.ple_embedding.context_len
                            id_state[slot, :ctx].copy_(history[0, -ctx:])
                        if self.tp_owner is not None:
                            self.tp_collect(params["backend"], x)
                        return x

        if self.mm_gate_off and self.mm_token_id is not None and int(ids.max()) >= FIRST_MM_EMBEDDING_INDEX:
            # Rows inside an image span: hashed as the placeholder (context for the text after them) but
            # left untouched themselves
            params["ple_keep_rows"] = (ids < FIRST_MM_EMBEDDING_INDEX).to(x.device, torch.float)
        if self.off_token_id is not None and bool((ids == self.off_token_id).any()):
            keep = (ids != self.off_token_id).to(x.device, torch.float)
            params["ple_keep_rows"] = keep * params["ple_keep_rows"] if "ple_keep_rows" in params else keep
        ids = self._prepare_ids(ids)
        ctx = self.ple_embedding.context_len
        win = self.conv_state_len

        history, rsl, slots = self._state_history(ids, params)
        if self._use_tp_compact(x, params):
            gate, value = self._compute_gate_value(x, history, params)
            if rsl is not None:
                _, id_state = rsl.get_state_tensors()
                for i, s in enumerate(slots):
                    if save_history:
                        wi = min(id_state.shape[-1], history.shape[-1])
                        id_state[s, -wi:].copy_(history[i, -wi:])
                    else:
                        id_state[s, :ctx].copy_(history[i, -ctx:])
            keep = params.pop("ple_keep_rows", None)
            if keep is not None:
                value = (value * keep.half().unsqueeze(-1)).contiguous()
            else:
                value = value.contiguous()
            gate = gate.contiguous()
            backend = params["backend"]
            backend.broadcast(value, self.tp_owner)
            backend.broadcast(gate, self.tp_owner)
            return self._apply_gate_to_streams(x, gate, value)
        if rsl is not None:
            conv_state, id_state = rsl.get_state_tensors()
            cs = torch.stack([conv_state[s, :, :win] for s in slots]).to(x.device) if win else None
            delta, conv_stream = self.forward_streams(x, history, params, conv_state = cs)
            for i, s in enumerate(slots):
                if save_history:
                    if conv_stream is not None:
                        w = min(conv_state.shape[-1], conv_stream.shape[-1])
                        conv_state[s, :, -w:].copy_(conv_stream[i, :, -w:])
                    wi = min(id_state.shape[-1], history.shape[-1])
                    id_state[s, -wi:].copy_(history[i, -wi:])
                else:
                    if conv_stream is not None:
                        conv_state[s, :, :win].copy_(conv_stream[i, :, -win:])
                    id_state[s, :ctx].copy_(history[i, -ctx:])
        else:
            delta, _ = self.forward_streams(x, history, params)
        keep = params.pop("ple_keep_rows", None)
        if delta is not None and keep is not None:
            delta = delta * keep[:, :, None, None]
        out = x if delta is None else x + delta
        if self.tp_owner is not None:
            self.tp_collect(params["backend"], out)
        return out
