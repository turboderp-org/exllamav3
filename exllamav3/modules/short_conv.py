from __future__ import annotations
from typing_extensions import override
import os
import torch
import torch.nn.functional as F

from ..cache import Cache
from ..model.config import Config
from ..ext import exllamav3_ext as ext
from ..util.tensor import get_for_device, to2
from . import Module, Linear
from ..cache.recurrent import (
    mp_cache_recurrent_stash,
    mp_cache_recurrent_unstash,
    mp_cache_recurrent_clear,
    mp_recurrent_layers,
    new_checkpoint_handle,
    host_copy,
)

# Prefill internal sub-chunk size (tokens across batch) for bounding ShortConv scratch; 0 disables
_short_conv_sub_chunk = int(os.environ.get("EXL3_PREFILL_SUB_CHUNK", "4096"))



def mp_cache_short_conv_recurrent_rewind(local_context: dict, cache_id: int, slot: int, last_history, num_tokens):
    for l in mp_recurrent_layers(local_context, cache_id):
        l.rewind(slot, last_history, num_tokens)


class ShortConvState:

    def __init__(
        self,
        cache: Cache,
        slot: int,
        position: int,
        clear: bool = True,
        stashed: dict = None,
        test_state: bool = False,
        exported: bool = False,
    ):
        self.slot = slot
        self.position = position
        self.cache = cache
        self.last_history = 0
        self.exported = exported

        if not exported:
            assert test_state or position == 0 or stashed is not None, \
                "State must be new, restored from checkpoint or marked as a test state."

            if clear and stashed is None:
                if not self.cache.model.loaded_tp:
                    for l in self.cache.get_all_recurrent_layers().values():
                        l.clear(slot)
                else:
                    self.cache.model.tp_dispatch_all(mp_cache_recurrent_clear, (id(self.cache), self.slot))

            if stashed is not None:
                self.unstash(stashed)

            self.checkpoint_size = sum(
                l.get_checkpoint_size()
                for l in self.cache.get_all_recurrent_layers().values()
            )


    def free(self):
        self.cache.release_state(self)


    def rewind(self, num_tokens: int):
        if not self.cache.model.loaded_tp:
            for l in self.cache.get_all_recurrent_layers().values():
                l.rewind(self.slot, self.last_history, num_tokens)
        else:
            self.cache.model.tp_dispatch_all(mp_cache_short_conv_recurrent_rewind, (id(self.cache), self.slot, self.last_history, num_tokens))
        self.position -= num_tokens
        self.last_history = 0


    def rollback_capacity(self):
        # The state advances destructively; rewinding is only possible immediately after a forward pass that
        # recorded per-token history (speculative decoding), never at an arbitrary later point
        return 0


    def stash_header(self):
        return {
            "position": self.position,
            "checkpoint_size": self.checkpoint_size
        }


    def stash_layers(self, layers: dict):
        return {k: l.stash(self.slot) for k, l in layers.items()}


    def stash(self):
        stashed = self.stash_header()
        if not self.cache.model.loaded_tp:
            stashed.update(self.stash_layers(self.cache.get_all_recurrent_layers()))
        else:
            cp_handle = new_checkpoint_handle()
            self.cache.model.tp_dispatch_all(mp_cache_recurrent_stash, (id(self.cache), cp_handle, self.slot))
            stashed["tp_handle"] = cp_handle
        return stashed


    def unstash(self, stashed: dict):
        assert self.position == stashed["position"]
        if not self.cache.model.loaded_tp:
            for k, l in self.cache.get_all_recurrent_layers().items():
                l.unstash(self.slot, stashed[k])
        else:
            cp_handle = stashed["tp_handle"]
            self.cache.model.tp_dispatch_all(mp_cache_recurrent_unstash, (id(self.cache), cp_handle, self.slot))


    def post_advance(self):
        pass


    def tp_export(self):
        return ShortConvState(
            cache = id(self.cache),
            slot = self.slot,
            position = self.position,
            exported = True,
        )


    def reset(self):
        self.position = 0


class ShortConvLayerState:

    def __init__(
        self,
        module: ShortConv,
        max_batch_size: int,
        max_history: int,
        cache_id: int,
    ):
        self.module = module
        self.conv_state = torch.empty(
            (max_batch_size, module.hidden_size, module.conv_kernel_size + max_history),
            dtype = torch.half,
            device = "meta",
        )
        self.device = None
        self.max_history = max_history
        self.max_batch_size = max_batch_size
        self.cache_id = cache_id


    def get_checkpoint_size(self):
        return self.module.hidden_size * self.module.conv_kernel_size * 2


    def storage_size(self):
        return self.conv_state.numel() * self.conv_state.element_size()


    def alloc(self, device):
        self.conv_state = torch.empty_like(self.conv_state, device = device)
        self.conv_state.zero_()
        self.device = device


    def free(self):
        self.conv_state = torch.empty_like(self.conv_state, device = "meta")
        self.device = None


    def clear(self, idx: int):
        if self.device is not None:
            self.conv_state[idx].zero_()


    def get_state_tensors(self):
        return (self.conv_state,)


    def rewind(self, slot: int, last_history: int, num_tokens: int):
        # Without recorded history nothing was provisional: the rewind is a position correction
        # on the state object only (see GDNState.rewind)
        assert num_tokens >= 0 and (last_history == 0 or num_tokens <= last_history), \
            f"short-conv rewind: {num_tokens} tokens outside the recorded history of {last_history}"
        cdim = self.module.conv_kernel_size
        if last_history > 0:
            c_state = self.conv_state[slot, :, :cdim]
            p = self.conv_state.shape[-1] - num_tokens
            c_state_rewind = self.conv_state[slot, :, p - cdim : p]
            temp = c_state_rewind.clone()
            c_state.copy_(temp)


    def stash(self, slot, position: int = 0):
        cdim = self.module.conv_kernel_size
        return host_copy(self.conv_state[slot, :, :cdim])


    def unstash(self, slot, stashed, position: int = 0):
        cdim = self.module.conv_kernel_size
        self.conv_state[slot, :, :cdim].copy_(stashed)


    def tp_export(self, plan):
        return {
            "cls": ShortConvLayerState,
            "args": {
                "cache_id": self.cache_id,
                "max_history": self.max_history,
                "max_batch_size": self.max_batch_size,
            }
        }


class ShortConv(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int,
        hidden_size: int,
        conv_kernel_size: int,
        key_in: str,
        key_conv: str,
        key_out: str,
        qmap: str | None = None,
        out_dtype: torch.dtype | None = None,
        select_hq_bits: int = 0,
    ):
        super().__init__(config, key, None)
        self.module_name = "ShortConv"
        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.conv_kernel_size = conv_kernel_size
        self.out_dtype = out_dtype

        self.in_proj = Linear(
            config,
            f"{key}.{key_in}",
            hidden_size,
            hidden_size * 3,
            qmap = qmap + ".input" if qmap else None,
            out_dtype = torch.half,
            select_hq_bits = select_hq_bits,
            qgroup = key + ".in",
        )
        self.out_proj = Linear(
            config,
            f"{key}.{key_out}",
            hidden_size,
            hidden_size,
            qmap = qmap + ".output" if qmap else None,
            out_dtype = self.out_dtype,
            select_hq_bits = select_hq_bits,
            qgroup = key + ".out",
        )
        self.register_submodule(self.in_proj)
        self.register_submodule(self.out_proj)

        self.conv1d_weight = None
        self.conv1d_bias = None
        self.key_conv1d_weight = f"{key}.{key_conv}.weight"
        self.key_conv1d_bias = f"{key}.{key_conv}.bias"

        self.caps.update({"recurrent_cache": True})
        self.layer_state_cls = ShortConvLayerState

        self.recurrent_layers = []
        self.tp_recurrent_lookup = {}
        self.tp_reduce = False
        self.has_split_cache = False


    @override
    def optimizer_targets(self):
        return [[self.in_proj.optimizer_targets(), self.out_proj.optimizer_targets()]]


    def load_local(self, device, **kwargs):
        for rl in self.recurrent_layers:
            rl.alloc(device)


    @override
    def load(self, device: torch.Device, **kwargs):
        super().load(device, **kwargs)
        self.conv1d_weight = self.config.stc.get_tensor(self.key_conv1d_weight, self.device, optional = False, allow_bf16 = True)
        self.conv1d_bias = self.config.stc.get_tensor(self.key_conv1d_bias, self.device, optional = True, allow_bf16 = True)
        self.load_local(device, **kwargs)


    @override
    def unload(self):
        self.conv1d_weight = None
        self.conv1d_bias = None
        for cl in self.recurrent_layers:
            cl.free()
        super().unload()


    def _causal_conv1d(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor | None,
        recurrent_slots: torch.Tensor | None,
        history: bool,
        params: dict,
        slots_cpu: list[int] | None = None,
    ) -> torch.Tensor:
        bsz, dim, seqlen = x.shape
        weight = self.conv1d_weight.squeeze(1).contiguous()
        bias = self.conv1d_bias

        if conv_state is None:
            assert not history
            conv_state = torch.zeros((bsz, dim, self.conv_kernel_size), dtype = x.dtype, device = x.device)
            recurrent_slots_cpu = list(range(bsz))
        elif slots_cpu is not None:
            recurrent_slots_cpu = slots_cpu
        else:
            recurrent_slots_cpu = get_for_device(params, "recurrent_slots", "cpu").tolist()

        ys = []
        for i, slot in enumerate(recurrent_slots_cpu):
            state = conv_state[slot].unsqueeze(0)
            y = torch.cat([state[:, :, :self.conv_kernel_size], x[i].unsqueeze(0)], dim = -1)
            if history:
                write_size = min(conv_state.shape[-1], y.shape[-1])
                conv_state[slot, :, -write_size:].copy_(y[0, :, -write_size:])
            else:
                conv_state[slot, :, :self.conv_kernel_size].copy_(y[0, :, -self.conv_kernel_size:])
            y = F.conv1d(y.to(weight.dtype), weight.unsqueeze(1), bias, padding = 0, groups = dim)
            ys.append(y[:, :, -seqlen:].to(x.dtype))

        return torch.cat(ys, dim = 0).transpose(1, 2).contiguous()


    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        save_history = params.get("recurrent_history", False)

        rsg = params.get("recurrent_states")
        if rsg:
            recurrent_slots = get_for_device(params, "recurrent_slots", self.device)
            layer_instance = (self.layer_idx, params.get("layer_instance", 0))
            if rsg[0].exported:
                rsl = self.tp_recurrent_lookup[rsg[0].cache][layer_instance[1]]
            else:
                rsl = rsg[0].cache.get_recurrent_layer(layer_instance)
            (conv_state,) = rsl.get_state_tensors()
        else:
            recurrent_slots = None
            conv_state = None
            save_history = False

        sub = _short_conv_sub_chunk
        if (
            sub > 0 and bsz * seqlen > sub and seqlen > 1 and
            not save_history and
            "capture" not in params and "capture_sens" not in params
        ):
            sub_seq = max(1, sub // bsz)
            slots_cpu = None
            if conv_state is None:
                conv_state = torch.zeros(
                    (bsz, self.hidden_size, self.conv_kernel_size),
                    dtype = x.dtype, device = x.device,
                )
                slots_cpu = list(range(bsz))
            out = None
            for t0 in range(0, seqlen, sub_seq):
                t1 = min(t0 + sub_seq, seqlen)
                dt = t1 - t0
                xs = x[:, t0:t1]
                if not xs.is_contiguous():
                    xs = xs.contiguous()
                bc_x = self.in_proj.forward(xs, params)
                b, c, xv = bc_x.chunk(3, dim = -1)
                conv_input = (b * xv).transpose(1, 2).contiguous()
                conv_out = self._causal_conv1d(
                    conv_input, conv_state, recurrent_slots, False, params, slots_cpu = slots_cpu,
                )
                ys = self.out_proj.forward((c * conv_out).view(bsz, dt, self.hidden_size), params)
                if out is None:
                    out = torch.empty((bsz, seqlen, ys.shape[-1]), dtype = ys.dtype, device = ys.device)
                out[:, t0:t1].copy_(ys)
                del bc_x, b, c, xv, conv_input, conv_out, ys
            y = out
        else:
            bc_x = self.in_proj.forward(x, params)
            b, c, x = bc_x.chunk(3, dim = -1)
            conv_input = (b * x).transpose(1, 2).contiguous()
            conv_out = self._causal_conv1d(conv_input, conv_state, recurrent_slots, save_history, params)
            y = c * conv_out
            y = self.out_proj.forward(y.view(bsz, seqlen, self.hidden_size), params)

        if self.tp_reduce:
            params["backend"].all_reduce(y)

        return to2(y, out_dtype, self.out_dtype)


    @override
    def get_tensors(self):
        t = super().get_tensors()
        for x, k in [
            (self.conv1d_weight, self.key_conv1d_weight),
            (self.conv1d_bias, self.key_conv1d_bias),
        ]:
            if x is not None:
                t[k] = x
        return t


class ConvTailBank:
    """
    Recurrent state of the causal convolutions of one layer (CausalConv): the last inputs of each, side by
    side on the channel axis. The layer's recurrent state object owns one bank (SWALayerState, TailLayerState);
    each convolution works on its own channel range.

    Layout (slots, channels, kernel + max_history) fp16, the conv state of the GDN mixers (conv1d_update_kernel,
    ShortConvLayerState): columns [0, kernel) are the settled last inputs. A speculative pass (recurrent_history)
    records its inputs right-aligned at the end of the row instead, and the rewind that follows every such
    pass settles on one of the pass's positions.
    """

    def __init__(self, channels: int, kernel_size: int, max_batch_size: int, max_history: int):
        self.channels = channels
        self.kernel = kernel_size
        self.max_history = max_history
        self.buf = torch.empty((max_batch_size, channels, kernel_size + max_history), dtype = torch.half, device = "meta")

    def checkpoint_size(self) -> int:
        return self.kernel * self.channels * self.buf.element_size()

    def storage_size(self) -> int:
        return self.buf.numel() * self.buf.element_size()

    def alloc(self, device):
        self.buf = torch.zeros_like(self.buf, device = device)

    def free(self):
        self.buf = torch.empty_like(self.buf, device = "meta")

    def clear(self, slot: int):
        if self.buf.device.type != "meta":
            self.buf[slot].zero_()

    def rewind_job(self, slot: int, last_history: int, num_tokens: int):
        """Job for ext.batched_conv_rewind (see GDNLayerState.rewind_conv_job), None when nothing was
        provisional: without recorded history a rewind is a position correction on the state object only"""
        if last_history == 0:
            return None
        assert 0 <= num_tokens <= min(last_history, self.max_history), \
            f"conv tail rewind: {num_tokens} tokens outside the recorded history of {last_history}"
        cs = self.buf
        es = cs.element_size()
        base = cs.data_ptr() + slot * cs.stride(0) * es
        return ext.ConvRewindJob(
            base + (cs.shape[-1] - num_tokens - self.kernel) * es,
            base,
            cs.shape[1],
            self.kernel,
            cs.stride(1),
        )

    def rewind(self, slot: int, last_history: int, num_tokens: int):
        job = self.rewind_job(slot, last_history, num_tokens)
        if job is not None:
            ext.batched_conv_rewind([job], torch.device(self.buf.device).index)

    def stash(self, slot: int) -> torch.Tensor:
        return host_copy(self.buf[slot, :, : self.kernel])

    def unstash(self, slot: int, stashed: torch.Tensor):
        self.buf[slot, :, : self.kernel].copy_(stashed)


class CausalConv(Module):
    """
    Short causal depthwise convolution over the sequence with a residual, (conv(x) + x) / sqrt(taps + 1), as the
    Inkling2 family runs it on key and value projections and on sublayer outputs (reference: transformers
    Inkling2ShortConvolution / Inkling2DynamicShortConvolution). The residual and the scale are folded into
    the taps at load, which leaves a plain convolution for the conv update kernel of the GDN mixers.

    dynamic: per-token taps projected from a second input and shared within each head are added to the static
    per-channel taps (taps = 2 * kernel in the scale). The static taps are then stored (kernel, channels),
    indexed by backward distance; the plain form stores a conv1d weight (channels, 1, kernel).

    Recurrent state: the last inputs, in the channel range [tail_offset, tail_offset + channels) of the layer's
    ConvTailBank. The module that owns the layer's recurrent state assigns the range and is found through
    layer_idx; without recurrent states in params the sequence starts from zeros.
    """

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int,
        channels: int,
        kernel_size: int,
        dynamic: bool = False,
        dyn_features: int = 0,
        num_heads: int = 1,
        key_weight: str = "weight",
        key_static: str = "static_w",
        key_dyn_proj: str = "weight_proj",
        out_dtype: torch.dtype | None = None,
    ):
        super().__init__(config, key, None)
        self.layer_idx = layer_idx
        self.channels = channels
        self.kernel_size = kernel_size
        self.dynamic = dynamic
        self.dyn_features = dyn_features
        self.num_heads = num_heads
        self.key_weight = f"{key}.{key_static if dynamic else key_weight}"
        self.key_dyn_proj = f"{key}.{key_dyn_proj}" if dynamic else None
        self.out_dtype = out_dtype
        self.scale = (2 * kernel_size + 1 if dynamic else kernel_size + 1) ** -0.5
        self.tail_offset = 0
        self.tp_recurrent_lookup = {}
        self.weight = None          # (channels, kernel) fp32 in conv1d order (the last tap is the current
                                    # token), residual and scale folded in
        self.dyn_proj = None        # (heads * kernel, dyn_features) fp32, scale folded in
        self.stored = {}

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        stc = self.config.stc
        k = self.kernel_size
        w = stc.get_tensor(self.key_weight, device, allow_bf16 = True, no_defer = True)
        self.stored = {self.key_weight: w}
        if self.dynamic:
            assert tuple(w.shape) == (k, self.channels), f"{self.key_weight}: shape {tuple(w.shape)}"
            w = w.float().flip(0).T
            p = stc.get_tensor(self.key_dyn_proj, device, allow_bf16 = True, no_defer = True)
            assert tuple(p.shape) == (self.num_heads * k, self.dyn_features)
            self.stored[self.key_dyn_proj] = p
            self.dyn_proj = (p.float() * self.scale).contiguous()
        else:
            assert tuple(w.shape) == (self.channels, 1, k), f"{self.key_weight}: shape {tuple(w.shape)}"
            w = w.float().view(self.channels, k)
        w = w * self.scale
        w[:, k - 1] += self.scale
        self.weight = w.contiguous()

    @override
    def unload(self):
        self.device = None
        self.weight = None
        self.dyn_proj = None
        self.stored = {}

    @override
    def get_tensors(self):
        return {k: (v.half() if v.dtype == torch.bfloat16 else v).contiguous() for k, v in self.stored.items()}

    @override
    def weights_numel(self):
        return self.kernel_size * self.channels + (self.num_heads * self.kernel_size * self.dyn_features if self.dynamic else 0)

    def tails(self, params: dict) -> ConvTailBank:
        """The layer's tail bank for the recurrent states and layer instance of a forward"""
        rsg = params["recurrent_states"]
        instance = params.get("layer_instance") or 0
        if rsg[0].exported:
            return self.tp_recurrent_lookup[rsg[0].cache][instance].tails
        return rsg[0].cache.get_recurrent_layer((self.layer_idx, instance)).tails

    def _dyn_taps(self, dyn_input: torch.Tensor, bsz: int, seq_len: int) -> torch.Tensor:
        """(bsz, seq, heads, kernel) tap offsets by backward distance"""
        return torch.nn.functional.linear(dyn_input.float(), self.dyn_proj).view(bsz, seq_len, self.num_heads, self.kernel_size)

    def forward_reference(self, x: torch.Tensor, dyn_input: torch.Tensor | None = None) -> torch.Tensor:
        """Torch form on a whole sequence starting from zeros, fp32: the reference the kernel is tested
        against, and the path of a module on the CPU"""
        bsz, seq_len, ch = x.shape
        k = self.kernel_size
        x = x.float()
        xp = torch.nn.functional.pad(x, (0, 0, k - 1, 0))
        taps = self.weight.T            # (kernel, channels), taps[j] on the input k - 1 - j steps back
        y = torch.zeros_like(x)
        if self.dynamic:
            dyn = self._dyn_taps(dyn_input, bsz, seq_len)
            for j in range(k):
                w = taps[j].view(self.num_heads, -1) + dyn[..., k - 1 - j].unsqueeze(-1)
                y += (xp[:, j : j + seq_len].view(bsz, seq_len, self.num_heads, -1) * w).view(bsz, seq_len, ch)
        else:
            for j in range(k):
                y += xp[:, j : j + seq_len] * taps[j]
        return y

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
        dyn_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, ch = x.shape
        rsg = params.get("recurrent_states")
        if not x.is_cuda:
            assert not rsg, "CausalConv: recurrent state needs a CUDA device"
            return to2(self.forward_reference(x, dyn_input), out_dtype, self.out_dtype)

        # fp16 or fp32 in, out of the same type or fp32; the per-token taps go with fp16 activations
        if self.dynamic or x.dtype not in (torch.half, torch.float):
            x = x.half()
        x = x.contiguous()
        want = out_dtype or self.out_dtype
        out = torch.empty_like(x, dtype = torch.float if want == torch.float and not self.dynamic else x.dtype)
        dyn = self._dyn_taps(dyn_input, bsz, seq_len).contiguous() if self.dynamic else None

        if rsg:
            state = self.tails(params).buf
            slots = get_for_device(params, "recurrent_slots", self.device)
            history = bool(params.get("recurrent_history"))
            incremental = history and bool(params.get("recurrent_spec_step"))
            offset = self.tail_offset
        else:
            state = torch.zeros((bsz, ch, self.kernel_size), dtype = torch.half, device = x.device)
            slots, history, incremental, offset = None, False, False, 0

        ext.cuda_causal_conv1d_update(
            x, state, slots, self.weight, None, out, False, history, incremental,
            dyn = dyn, token_major = True, state_offset = offset,
        )
        return to2(out, out_dtype, self.out_dtype)

    def into_stack(self, x: torch.Tensor, params: dict, stack: torch.Tensor, push_slot: int = -1) -> bool:
        """A settled step with the result folded into a residual stack (bsz, seq, slots, channels) fp32 in the
        same pass: added to slot 0, or with push_slot slot 0 moves there first and starts over from the
        result. False when the step does not qualify (the caller then runs forward and updates the stack)"""
        rsg = params.get("recurrent_states")
        if (
            self.dynamic or not x.is_cuda or params.get("recurrent_history") or
            stack.dtype != torch.float or not stack.is_contiguous()
        ):
            return False
        bsz, seq_len, ch = x.shape
        if x.dtype not in (torch.half, torch.float):
            x = x.half()
        x = x.contiguous()
        if rsg:
            state = self.tails(params).buf
            slots = get_for_device(params, "recurrent_slots", self.device)
            offset = self.tail_offset
        else:
            state = torch.zeros((bsz, ch, self.kernel_size), dtype = torch.half, device = x.device)
            slots, offset = None, 0
        ext.causal_conv1d_into_stack(x, state, slots, self.weight, stack, push_slot = push_slot, state_offset = offset)
        return True

    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."
        return {
            "cls": CausalConv,
            "kwargs": {
                "key": self.key,
                "layer_idx": self.layer_idx,
                "channels": self.channels,
                "kernel_size": self.kernel_size,
                "dynamic": self.dynamic,
                "dyn_features": self.dyn_features,
                "num_heads": self.num_heads,
                "out_dtype": self.out_dtype,
            },
            # Exported post-load (residual and scale already folded in)
            "weight": producer.send(self.weight),
            "dyn_proj": producer.send(self.dyn_proj),
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        return CausalConv.tp_import_split(local_context, exported, plan, None)

    @staticmethod
    def tp_import_split(local_context, exported, plan, split):
        """split: (first, last) heads for head-wise K/V convs, None for replicated hidden-state convs"""
        consumer = local_context["consumer"]
        kwargs = dict(exported["kwargs"])
        if split is None:
            rows = taps = {}
        else:
            first, last = split
            width = kwargs["channels"] // kwargs["num_heads"]
            kwargs.update(channels = (last - first) * width, num_heads = last - first)
            rows = dict(slice_dim = 0, first = first * width, last = last * width)
            taps = dict(slice_dim = 0, first = first * kwargs["kernel_size"], last = last * kwargs["kernel_size"])
        module = CausalConv(config = None, **kwargs)
        module.device = local_context["device"]
        module.weight = consumer.recv(exported["weight"], cuda = True, **rows)
        module.dyn_proj = consumer.recv(exported["dyn_proj"], cuda = True, **taps)
        return module


def assign_conv_tails(convs: list | None, tp_recurrent_lookup: dict | None = None) -> list:
    """Give every CausalConv of one layer its channel range in the layer's tail bank"""
    convs = [c for c in (convs or []) if c is not None]
    offset = 0
    for c in convs:
        c.tail_offset = offset
        if tp_recurrent_lookup is not None:
            c.tp_recurrent_lookup = tp_recurrent_lookup
        offset += c.channels
    assert len({c.kernel_size for c in convs}) <= 1, "the convolutions of a layer share one tail bank"
    return convs


def tail_bank_tp_stash_spec(module) -> dict | None:
    """Disk-tier canonical layout spec for a layer's ConvTailBank (shape (channels, kernel)): k_conv and
    v_conv channels are split by kv head across ranks, while block-level site convs are replicated."""
    total_kv = getattr(module, "tp_kv_total", None)
    if total_kv is None:
        return None
    has_k = getattr(module, "tp_has_k_conv", False)
    has_v = getattr(module, "tp_has_v_conv", False)
    if not (has_k or has_v):
        return None
    first = module.tp_kv_first
    k_conv = getattr(module, "k_conv", None)
    v_conv = getattr(module, "v_conv", None)
    pieces = []
    canon = 0
    local = 0
    if has_k:
        g = total_kv * module.head_dim
        if k_conv is not None:
            l = k_conv.channels
            pieces.append((local, local + l, canon + first * module.head_dim))
            local += l
        canon += g
    if has_v:
        v_hd = getattr(module, "v_head_dim", module.head_dim)
        g = total_kv * v_hd
        if v_conv is not None:
            l = v_conv.channels
            pieces.append((local, local + l, canon + first * v_hd))
            local += l
        canon += g
    for c in getattr(module, "conv_tails", ()):
        if c is k_conv or c is v_conv:
            continue
        l = c.channels
        pieces.append((local, local + l, canon))
        local += l
        canon += l
    return {"dim": 0, "total": canon, "pieces": pieces}


def make_tail_bank(module, max_batch_size: int, max_history: int) -> ConvTailBank | None:
    convs = getattr(module, "conv_tails", None)
    if not convs:
        return None
    return ConvTailBank(sum(c.channels for c in convs), convs[0].kernel_size, max_batch_size, max_history)


class TailLayerState:
    """
    Recurrent layer state of a layer that keeps its keys and values in the paged cache and only has conv tails
    to carry (Attention with conv_tails). Same interface as SWALayerState, which carries the tails of the
    sliding-window layers next to its rings; the job-level state is SWATailState either way.
    """

    def __init__(self, module, max_batch_size: int, max_history: int, cache_id: int):
        self.module = module
        self.tails = make_tail_bank(module, max_batch_size, max_history)
        self.device = None
        self.max_history = max_history
        self.max_batch_size = max_batch_size
        self.cache_id = cache_id

    def get_checkpoint_size(self):
        return self.tails.checkpoint_size()

    def storage_size(self):
        return self.tails.storage_size()

    def alloc(self, device):
        self.tails.alloc(device)
        self.device = device

    def free(self):
        self.tails.free()
        self.device = None

    def clear(self, idx: int):
        self.tails.clear(idx)

    def get_state_tensors(self):
        return (self.tails.buf,)

    def rewind(self, slot: int, last_history: int, num_tokens: int):
        self.tails.rewind(slot, last_history, num_tokens)

    def stash(self, slot, cache_pos = 0):
        return (self.tails.stash(slot),)

    def tp_stash_pieces(self):
        return [tail_bank_tp_stash_spec(self.module)]

    def unstash(self, slot, stashed, cache_pos = 0):
        self.tails.unstash(slot, stashed[0])

    def tp_export(self, plan):
        return {
            "cls": TailLayerState,
            "args": {
                "cache_id": self.cache_id,
                "max_history": self.max_history,
                "max_batch_size": self.max_batch_size,
            }
        }
