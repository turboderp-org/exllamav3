from __future__ import annotations
from typing_extensions import override
import os
import torch
from ..model.config import Config
from ..model.model_tp_alloc import TPAllocation
from ..util.tensor import to2, get_for_device, g_tensor_cache
from ..util.backend import DECODE_MAX_BSZ
from ..ext import exllamav3_ext as ext
from . import Module, RMSNorm
from .short_conv import CausalConv
from .attn_residual_triton import gate_many, gate_many_ok, gate_weights_exact

# Block attention residuals (Inkling2 family; reference: transformers models/inkling2,
# Inkling2BlockAttentionResidual, and models/inkling2_loop for the loop messages).
#
# There is no single residual stream. The layers are grouped in blocks; the state entering each block is
# kept as a "block state", and the input of every sublayer is a softmax mix, by a learned query, over the
# RMS-normed block states and the running state of the current block. The first layer of a block starts the
# running state over from its attention output.
#
# The state passed between modules is a (bsz, seq, slots, hidden) fp32 stack:
#
#   slot 0                              running state of the current block
#   slots 1 .. max_blocks               block states, in order
#   slots max_blocks + 1, + 2           looped models: the two states a pass hands to the next one
#
# How many block states are valid at a site is static per layer, so the stack carries no count.
#
# Looped models (Inkling2Loop) run a range of layers several times. Every pass after the first starts over
# from the state at loop entry and receives "messages" from the pass before: per sublayer input a learned
# query mixes the two states the previous pass left behind, and a low-rank gate blends the message into the
# input, (1 - tanh(forget)) * x + tanh(gain) * message. Everything here is per position; the passes share no
# state across positions other than each pass's own cache (layer instances, see Model.prepare_layer_map).
#
# AttnResidual implements the site interface TransformerBlock uses for hyperconnections (attn_hc / mlp_hc:
# mix_norm before the sublayer, apply_ after it).

SLOT_STATE = 0
SLOT_BLOCKS = 1
NUM_PREV = 2

# Decode-sized steps run each half of a site as one call (ext.BC_AttnResidual)
BC_MAX_BSZ = DECODE_MAX_BSZ
BC_MAX_QLEN = 16
BC_MAX_ROWS = 128

# Prefill internal sub-chunk size (tokens across batch) for bounding AttnResidual fp32 mix/gate scratch; 0 disables
_ar_sub_chunk = int(os.environ.get("EXL3_PREFILL_SUB_CHUNK", "4096"))

# Rows from which the message gates run as tiled kernels (gate_many)
GATE_MANY_ROWS = 257

# Rows up to which ext.attn_res_gate runs its deterministic per-row kernels (ARG_WIDE_ROWS)
GATE_KERNEL_ROWS = 256


def stack_slots(max_blocks: int) -> int:
    return 1 + max_blocks + NUM_PREV


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim = -1, keepdim = True) + eps)


class ExpandBlockStates(Module):
    """Hidden state -> residual stack with the state in slot 0, fp32"""

    def __init__(self, config: Config | None, key: str, max_blocks: int):
        super().__init__(config = config, key = key, qmap = None)
        self.max_blocks = max_blocks

    @override
    def optimizer_targets(self):
        return []

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        bsz, seq_len, dim = x.shape
        stack = torch.zeros((bsz, seq_len, stack_slots(self.max_blocks), dim), dtype = torch.float, device = x.device)
        stack[:, :, SLOT_STATE] = x
        return stack

    def tp_export(self, plan, producer):
        return {
            "cls": ExpandBlockStates,
            "kwargs": {"key": self.key, "max_blocks": self.max_blocks},
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        module = ExpandBlockStates(config = None, **exported["kwargs"])
        module.device = local_context["device"]
        return module


class MessageGate(Module):
    """
    Low-rank gate blending a message into a sublayer input: (1 - tanh(F d)) * x + tanh(G d) * m with
    d = D cat(rms(x), rms(m)). Tensors {key}.down_weight (rank, 2 * hidden), .forget_weight and .gain_weight
    (hidden, rank), kept unquantized.
    """

    def __init__(self, config: Config | None, key: str, hidden_size: int, rank: int, rms_norm_eps: float):
        super().__init__(config, key, None)
        self.hidden_size = hidden_size
        self.rank = rank
        self.rms_norm_eps = rms_norm_eps
        self.down = self.forget_t = self.gain_t = None
        self.stored = {}

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        self.stored = {
            f"{self.key}.{n}_weight":
                self.config.stc.get_tensor(f"{self.key}.{n}_weight", device, allow_bf16 = True, no_defer = True)
            for n in ("down", "forget", "gain")
        }
        down, forget, gain = (t.float() for t in self.stored.values())
        assert tuple(down.shape) == (self.rank, 2 * self.hidden_size), f"{self.key}: down_weight shape"
        # forget and gain transposed, (rank, hidden): the layout the gate kernel walks
        self.down, self.forget_t, self.gain_t = down.contiguous(), forget.T.contiguous(), gain.T.contiguous()

    @override
    def unload(self):
        self.device = None
        self.down = self.forget_t = self.gain_t = None
        self.stored = {}

    @override
    def get_tensors(self):
        return {k: (v.half() if v.dtype == torch.bfloat16 else v).contiguous() for k, v in self.stored.items()}

    @override
    def weights_numel(self):
        return 4 * self.rank * self.hidden_size

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None,
                message: torch.Tensor | None = None) -> torch.Tensor:
        d = torch.cat((_rms(x, self.rms_norm_eps), _rms(message, self.rms_norm_eps)), dim = -1)
        d = torch.nn.functional.linear(d, self.down)
        forget = torch.tanh(torch.matmul(d, self.forget_t))
        gain = torch.tanh(torch.matmul(d, self.gain_t))
        return (1.0 - forget) * x + gain * message

    @override
    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        return [TPAllocation(
            key = self.key,
            storage_per_device = self.weights_numel() * torch.float.itemsize,
        )]

    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."
        return {
            "cls": MessageGate,
            "kwargs": {
                "key": self.key,
                "hidden_size": self.hidden_size,
                "rank": self.rank,
                "rms_norm_eps": self.rms_norm_eps,
            },
            "down": producer.send(self.down),
            "forget_t": producer.send(self.forget_t),
            "gain_t": producer.send(self.gain_t),
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        module = MessageGate(config = None, **exported["kwargs"])
        module.device = local_context["device"]
        module.down = consumer.recv(exported["down"], cuda = True)
        module.forget_t = consumer.recv(exported["forget_t"], cuda = True)
        module.gain_t = consumer.recv(exported["gain_t"], cuda = True)
        return module


class AttnResidual(Module):
    """
    One sublayer site of a block-attention-residual stack, or the final collapse before the model norm.

    Before the sublayer (mix_norm): mix the block states and the running state with this site's queries, one
    per role (a full-attention layer takes separate query, key and value inputs: 3 roles), blend in the loop
    messages on a later pass, and apply the role norms. Returns (bsz, seq, hidden) for one role,
    (bsz, seq, roles, hidden) otherwise, half.

    After the sublayer (apply_): run the output convolution and add the result to the running state. A site
    with push_block (the attention site of a block's first layer) first moves the running state to the next
    block state slot and starts the running state over from the output.

    As a module in the model's list (forward) it is the final collapse: one mix, (bsz, seq, hidden).

    Returns from mix_norm: the kernel form hands a site with several roles a tuple of (bsz, seq, hidden)
    inputs, the torch form (CPU, or norms the kernel does not cover) one (bsz, seq, roles, hidden) tensor.

    Decode-sized steps on a CUDA device go through ext.BC_AttnResidual: the same kernels, one call for the
    mix and one for the apply.

    queries: tensor key of this site's (hidden,) or (roles, hidden) queries; None for a site that reads the
        running state as it is (the first layer's attention)
    num_blocks: block states valid when this site mixes
    norms: one RMSNorm shared by all roles, or one per role; applied after the mix (and the message gates)
    gates / message_queries: looped layers. One MessageGate per role and, per role, the (tensor key, row) of
        its message query. With gates the site always returns one input per gate, since a later pass gates
        each role differently even where the first pass feeds all of them the same input
    loop_entry: first site of the looped range: on a later pass, hand the previous pass's states to the
        message slots and start over from the state at loop entry (block state loop_entry_block)
    """

    def __init__(
        self,
        config: Config | None,
        key: str,
        hidden_size: int,
        max_blocks: int,
        num_blocks: int,
        queries: str | None,
        norms: list[RMSNorm] | None = None,
        gates: list[MessageGate] | None = None,
        message_queries: list[tuple[str, int]] | None = None,
        conv: CausalConv | None = None,
        push_block: bool = False,
        loop_entry: bool = False,
        loop_entry_block: int = 0,
        loop_num_blocks: int = 0,
        mix_eps: float = 1e-6,
        out_dtype: torch.dtype | None = None,
    ):
        super().__init__(config, key, None)
        self.hidden_size = hidden_size
        self.max_blocks = max_blocks
        self.num_blocks = num_blocks
        self.key_queries = queries
        self.norms = norms or []
        self.gates = gates or []
        self.message_queries = message_queries or []
        self.conv = conv
        self.push_block = push_block
        self.loop_entry = loop_entry
        self.loop_entry_block = loop_entry_block
        self.loop_num_blocks = loop_num_blocks
        self.mix_eps = mix_eps
        self.out_dtype = out_dtype
        assert len(self.message_queries) == len(self.gates)
        assert not push_block or num_blocks < max_blocks
        for m in self.norms + self.gates + [self.conv]:
            self.register_submodule(m)
        self.queries = None             # (roles, hidden) fp32
        self.msg_queries = None         # (roles, hidden) fp32
        self.stored = {}

        # Kernel forms (ext.attn_res_mix, ext.attn_res_gate): the mix, the gates and the role norms of a site
        # in one launch each, when the norms are plain weighted RMS norms
        self.src_slots = list(range(SLOT_BLOCKS, SLOT_BLOCKS + num_blocks)) + [SLOT_STATE]
        self.prev_slots = [SLOT_BLOCKS + max_blocks + i for i in range(NUM_PREV)]
        self.fuse_norms = all(
            isinstance(n, RMSNorm) and n.groups == 1 and not n.span_heads and n.constant_scale == 1.0 and
            n.rms_norm_eps == self.norms[0].rms_norm_eps
            for n in self.norms
        )
        self.use_kernels = False
        self.norm_w = None              # (1 or roles, hidden) fp32
        self.gate_w = None              # down (gates, rank, 2 * hidden), forget, gain (gates, rank, hidden) fp32
        self.gate_w_fp16 = None         # exact fp16 copy of gate_w for gate_many (halves weight bandwidth)
        self.gate_many = False          # prefill-sized gates through gate_many (weights exact in half precision)
        self.bc = None
        self.bc_scratch = {}

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        self.stored = {}
        if self.key_queries is not None:
            q = stc.get_tensor(self.key_queries, device, allow_bf16 = True, no_defer = True)
            self.stored[self.key_queries] = q
            self.queries = q.float().view(-1, self.hidden_size).contiguous()
        if self.message_queries:
            rows = []
            for k, row in self.message_queries:
                if k not in self.stored:
                    self.stored[k] = stc.get_tensor(k, device, allow_bf16 = True, no_defer = True)
                rows.append(self.stored[k][row].float())
            self.msg_queries = torch.stack(rows).contiguous()
        self.load_local(device)

    def load_local(self, device):
        """Prepare kernel forms over the loaded queries, norms and gates"""
        on_cuda = torch.device(device).type == "cuda"
        self.use_kernels = bool(self.norms) and self.fuse_norms and self.queries is not None and on_cuda
        if self.gates and on_cuda:
            # One stacked copy per weight, which the gate modules then share
            self.gate_w = tuple(torch.stack([getattr(g, n) for g in self.gates]).contiguous() for n in ("down", "forget_t", "gain_t"))
            for i, g in enumerate(self.gates):
                g.down, g.forget_t, g.gain_t = (w[i] for w in self.gate_w)
            self.gate_many = gate_weights_exact(*self.gate_w)
            self.gate_w_fp16 = tuple(w.half().contiguous() for w in self.gate_w) if self.gate_many else None

    @override
    def unload(self):
        super().unload()
        self.queries = None
        self.msg_queries = None
        self.use_kernels = False
        self.norm_w = None
        self.gate_w = None
        self.gate_w_fp16 = None
        self.gate_many = False
        self.bc = None
        self.bc_scratch = {}
        self.stored = {}

    @override
    def weights_numel(self):
        n = super().weights_numel()
        if self.key_queries is not None and self.queries is not None:
            n += self.queries.numel()
        return n

    def _mix(self, states: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        """states (bsz, seq, n, hidden) fp32 -> (bsz, seq, roles, hidden): softmax over the normed states"""
        states = _rms(states, self.mix_eps)
        w = torch.softmax(torch.matmul(states, queries.T) * self.hidden_size ** -0.5, dim = 2)
        return torch.matmul(w.transpose(2, 3), states)

    def _sources(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_blocks == 0:
            return x[:, :, SLOT_STATE : SLOT_STATE + 1]
        return torch.cat((x[:, :, SLOT_BLOCKS : SLOT_BLOCKS + self.num_blocks], x[:, :, SLOT_STATE : SLOT_STATE + 1]), dim = 2)

    def _restart(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        """Later pass through the looped range: previous pass's block states and final state -> message
        slots, running state <- state at loop entry"""
        if not ("quant_preserve" in params or "capture" in params):
            # (conversion forwards the same stored state twice, see HyperConnection.apply_)
            x = x.contiguous()
        else:
            x = x.clone()
        prev = SLOT_BLOCKS + self.max_blocks
        first = SLOT_BLOCKS + self.loop_entry_block + 1
        n = self.loop_num_blocks - 1
        assert n + 1 == NUM_PREV, "the message slots hold the loop's later block states and its final state"
        x[:, :, prev : prev + n] = x[:, :, first : first + n]
        x[:, :, prev + n] = x[:, :, SLOT_STATE]
        x[:, :, SLOT_STATE] = x[:, :, SLOT_BLOCKS + self.loop_entry_block]
        return x

    def _mix_kernel(self, x: torch.Tensor, slots: list, queries: torch.Tensor, normed: bool) -> torch.Tensor:
        """(roles, bsz, seq, hidden): the mix of the given stack slots per query; normed: role norms applied,
        fp16, else fp32"""
        bsz, seq_len = x.shape[:2]
        out = torch.empty((queries.shape[0], bsz, seq_len, self.hidden_size), dtype = torch.half if normed else torch.float, device = x.device)
        ext.attn_res_mix(x, slots, queries, self.norm_w if normed else None, out, self.mix_eps, self.norms[0].rms_norm_eps if normed else 0.0)
        return out

    def _norm_weights(self) -> torch.Tensor | None:
        """(1 or roles, hidden) fp32 weights of the role norms for the kernels, None when the kernels do not
        cover the norms. Built at first use: the weights of the norms may still be on their way when this
        module loads"""
        if self.norm_w is None and self.norms and self.fuse_norms:
            self.norm_w = torch.stack([
                torch.ones(self.hidden_size, device = self.device) if n.unweighted else n.weight.data.float() + n.constant_bias
                for n in self.norms
            ]).contiguous()
        return self.norm_w

    def _bc_site(self):
        """The site's ext.BC_AttnResidual, built at first use (see _norm_weights)"""
        if self.bc is None:
            gated = bool(self.gates) and self.gate_w is not None
            conv = self.conv
            self.bc = ext.BC_AttnResidual(
                dim = self.hidden_size,
                src_slots = self.src_slots,
                prev_slots = self.prev_slots if gated else [],
                queries = self.queries,
                norm_w = self._norm_weights(),
                msg_queries = self.msg_queries if gated else None,
                gate_down = self.gate_w[0] if gated else None,
                gate_forget = self.gate_w[1] if gated else None,
                gate_gain = self.gate_w[2] if gated else None,
                mix_eps = self.mix_eps,
                norm_eps = self.norms[0].rms_norm_eps if self.norms else 0.0,
                gate_eps = self.gates[0].rms_norm_eps if gated else 0.0,
                conv_weight = conv.weight if conv is not None else None,
                conv_offset = conv.tail_offset if conv is not None else 0,
                push_slot = SLOT_BLOCKS + self.num_blocks if self.push_block else -1,
            )
        return self.bc

    def _bc_scratch(self, bc, rows: int) -> torch.Tensor | None:
        """Scratch for a step of this many rows: sliced from a single fixed max-capacity static per device"""
        sc = self.bc_scratch.get(rows, False)
        if sc is False:
            n = bc.scratch_size(rows)
            if n:
                cap = max(n, bc.scratch_size(BC_MAX_ROWS))
                sc = g_tensor_cache.get(self.device, (cap,), torch.float, "attn_res_scratch")[:n]
            else:
                sc = None
            self.bc_scratch[rows] = sc
        return sc

    def _bc_mix(self, x: torch.Tensor, later_pass: bool, normed: bool) -> torch.Tensor:
        """(roles, bsz, seq, hidden) through the site's mix call: fp16 with the role norms, else fp32"""
        bsz, seq_len = x.shape[:2]
        bc = self._bc_site()
        roles = len(self.gates) if later_pass else self.queries.shape[0]
        y = torch.empty((roles, bsz, seq_len, self.hidden_size), dtype = torch.half if normed else torch.float, device = x.device)
        bc.mix(x, y, later_pass, self._bc_scratch(bc, bsz * seq_len) if later_pass else None)
        return y

    def _mix_norm_kernel(self, x: torch.Tensor, params: dict, later_pass: bool):
        """mix_norm in one launch, four on a later pass of a loop: one (bsz, seq, hidden) fp16 input, or a
        tuple of them, one per role"""
        bsz, seq_len = x.shape[:2]
        rows = bsz * seq_len
        if bsz <= BC_MAX_BSZ and seq_len <= BC_MAX_QLEN and rows <= BC_MAX_ROWS:
            y = self._bc_mix(x, later_pass, True)
            return y[0] if y.shape[0] == 1 else tuple(y.unbind(0))
        self._norm_weights()
        if not later_pass:
            y = self._mix_kernel(x, self.src_slots, self.queries, True)
        else:
            n_roles = self.msg_queries.shape[0]
            gate_eps = self.gates[0].rms_norm_eps
            y = torch.empty((n_roles, bsz, seq_len, self.hidden_size), dtype = torch.half, device = x.device)
            sub = _ar_sub_chunk
            sub_seq = max(1, sub // bsz) if (sub > 0 and rows > sub and seq_len > 1) else seq_len
            for t0 in range(0, seq_len, sub_seq):
                t1 = min(t0 + sub_seq, seq_len)
                dt = t1 - t0
                r_sub = bsz * dt
                x_sub = x[:, t0:t1]
                if not x_sub.is_contiguous():
                    x_sub = x_sub.contiguous()
                a = torch.empty((self.queries.shape[0], r_sub, self.hidden_size), dtype = torch.float, device = x.device)
                m = torch.empty((n_roles, r_sub, self.hidden_size), dtype = torch.float, device = x.device)
                rms_a = torch.empty((a.shape[0], r_sub), dtype = torch.float, device = x.device)
                rms_m = torch.empty((n_roles, r_sub), dtype = torch.float, device = x.device)
                ext.attn_res_mix2(
                    x_sub, self.src_slots, self.queries, a, self.prev_slots, self.msg_queries, m, self.mix_eps,
                    rms0 = rms_a, rms1 = rms_m, rms_eps = gate_eps,
                )
                assert a.shape[0] in (1, n_roles)
                y_sub = y if (t0 == 0 and t1 == seq_len) else torch.empty(
                    (n_roles, bsz, dt, self.hidden_size), dtype = torch.half, device = x.device
                )
                if "backend" in params and r_sub > GATE_KERNEL_ROWS:
                    # TP determinism: keep replicated gate outputs bit-identical across heterogeneous GPUs
                    # (feeding MoE routing) by running the per-row kernels in <= GATE_KERNEL_ROWS slices
                    y_rows = y_sub.view(n_roles, r_sub, self.hidden_size)
                    for i in range(0, r_sub, GATE_KERNEL_ROWS):
                        j = min(i + GATE_KERNEL_ROWS, r_sub)
                        y_ = torch.empty((n_roles, j - i, self.hidden_size), dtype = torch.half, device = x.device)
                        ext.attn_res_gate(
                            a[:, i : j].contiguous(), m[:, i : j].contiguous(), *self.gate_w, self.norm_w, y_,
                            gate_eps, self.norms[0].rms_norm_eps,
                            rms_a = rms_a[:, i : j].contiguous(), rms_m = rms_m[:, i : j].contiguous(),
                        )
                        y_rows[:, i : j] = y_
                elif (
                    self.gate_many and r_sub >= GATE_MANY_ROWS and self.norm_w is not None and
                    gate_many_ok(n_roles, r_sub, self.hidden_size, self.gate_w[0].shape[1])
                ):
                    gate_many(a, m, *(self.gate_w_fp16 or self.gate_w), self.norm_w, y_sub, rms_a, rms_m, self.norms[0].rms_norm_eps)
                else:
                    # (decode rows: the low-rank products per row in the kernels; more rows: as matrix products)
                    ext.attn_res_gate(
                        a, m, *self.gate_w, self.norm_w, y_sub, gate_eps, self.norms[0].rms_norm_eps,
                        rms_a = rms_a, rms_m = rms_m,
                    )
                if y_sub is not y:
                    y[:, :, t0:t1].copy_(y_sub)
                del a, m, rms_a, rms_m, y_sub
        return y[0] if y.shape[0] == 1 else tuple(y.unbind(0))

    def mix_norm(self, x: torch.Tensor, params: dict, norm):
        """Site interface (HyperConnection.mix_norm): (post, comb, y, normed). post carries the stack, which a
        loop restart replaces; the norms are always applied here"""
        if x.dtype != torch.float:
            x = x.float()       # (a converter may store the stack in half precision between modules)
        later_pass = bool(self.gates) and (params.get("layer_instance") or 0) > 0
        if self.loop_entry and later_pass:
            x = self._restart(x, params)

        if self.use_kernels and x.is_cuda:
            x = x.contiguous()
            return x, None, self._mix_norm_kernel(x, params, later_pass), True

        if self.queries is None:
            y = x[:, :, SLOT_STATE : SLOT_STATE + 1]
        else:
            y = self._mix(self._sources(x), self.queries)

        roles = max(y.shape[2], len(self.gates) if later_pass else 1)
        if later_pass:
            prev = SLOT_BLOCKS + self.max_blocks
            messages = self._mix(x[:, :, prev : prev + NUM_PREV], self.msg_queries)
            y = [
                g.forward(y[:, :, min(i, y.shape[2] - 1)], params, message = messages[:, :, i])
                for i, g in enumerate(self.gates)
            ]
        else:
            y = list(y.unbind(2))

        if self.norms:
            y = [self.norms[min(i, len(self.norms) - 1)].forward(y_, params, out_dtype = torch.half) for i, y_ in enumerate(y)]
        else:
            y = [y_.half() for y_ in y]
        y = y[0] if roles == 1 else torch.stack(y, dim = 2)
        return x, None, y, True

    def _bc_apply(self, x: torch.Tensor, y: torch.Tensor, params: dict) -> bool:
        """apply_ as one call, for a decode-sized step over the cache's conv tails; False when the step does
        not qualify"""
        conv = self.conv
        if not (
            x.is_cuda and y.dim() == 3 and y.dtype == torch.float and x.dtype == torch.float and
            y.shape[0] <= BC_MAX_BSZ and y.shape[1] <= BC_MAX_QLEN and y.shape[0] * y.shape[1] <= BC_MAX_ROWS and
            x.is_contiguous() and y.is_contiguous() and
            not ("quant_preserve" in params or "capture" in params) and
            (conv is None or (not conv.dynamic and conv.weight is not None))
        ):
            return False
        bsz, seq_len = y.shape[:2]
        state, slots, mode = None, None, 0
        if conv is not None:
            rsg = params.get("recurrent_states")
            if not rsg:
                return False
            state = conv.tails(params).buf
            slots = get_for_device(params, "recurrent_slots", self.device)
            history = bool(params.get("recurrent_history"))
            mode = 2 if history and params.get("recurrent_spec_step") else 1 if history else 0
        bc = self._bc_site()
        bc.apply(y, x, state, slots, mode, self._bc_scratch(bc, bsz * seq_len))
        return True

    def apply_(self, x: torch.Tensor, y: torch.Tensor, post: torch.Tensor, comb, params: dict):
        """Site interface: fold the sublayer output y into the stack (post, see mix_norm)"""
        x = post
        if self._bc_apply(x, y, params):
            return x
        converting = "quant_preserve" in params or "capture" in params
        # Convolution and stack update in one pass over the chunk
        if self.conv is not None and not converting and \
                self.conv.into_stack(y, params, x, SLOT_BLOCKS + self.num_blocks if self.push_block else -1):
            return x
        if self.conv is not None:
            y = self.conv.forward(y, params, out_dtype = torch.float)
        else:
            y = y.float()
        # Conversion forwards the same stored state twice, so no in-place update there
        if converting:
            x = x.clone()
        if self.push_block:
            x[:, :, SLOT_BLOCKS + self.num_blocks] = x[:, :, SLOT_STATE]
            x[:, :, SLOT_STATE] = y
        else:
            x[:, :, SLOT_STATE] += y
        return x

    def export_state(self, x: torch.Tensor) -> torch.Tensor:
        """The hidden state a layer hands on, for consumers outside the stack (drafters): the running state"""
        return x[:, :, SLOT_STATE].to(torch.half, copy = True)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        x = x.float()
        if x.is_cuda:
            x = x.contiguous()
            if x.shape[0] <= BC_MAX_BSZ and x.shape[1] <= BC_MAX_QLEN and x.shape[0] * x.shape[1] <= BC_MAX_ROWS and not self.norms:
                y = self._bc_mix(x, False, False)[0]
            else:
                y = self._mix_kernel(x, self.src_slots, self.queries, False)[0]
        else:
            y = self._mix(self._sources(x), self.queries)[:, :, 0]
        return to2(y, out_dtype, self.out_dtype)

    @override
    def get_tensors(self):
        # Only what sits under this module's key: query tensors are addressed by their checkpoint keys, which
        # several sites may share (the message queries of a loop) and which the model carries over as they are
        # (Model.get_additional_compiled_tensors)
        return {k: (v.half() if v.dtype == torch.bfloat16 else v).contiguous()
                for k, v in self.stored.items() if k.startswith(self.key + ".")}

    @override
    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        tpa = TPAllocation(
            key = self.key,
            overhead_per_device = stack_slots(self.max_blocks) * self.hidden_size * torch.float.itemsize,
        )
        return super().make_tp_allocation(options) + [tpa]

    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."

        def _export(child):
            return child.tp_export(plan, producer) if child is not None else None

        return {
            "cls": AttnResidual,
            "kwargs": {
                "key": self.key,
                "hidden_size": self.hidden_size,
                "max_blocks": self.max_blocks,
                "num_blocks": self.num_blocks,
                "queries": self.key_queries,
                "message_queries": self.message_queries,
                "push_block": self.push_block,
                "loop_entry": self.loop_entry,
                "loop_entry_block": self.loop_entry_block,
                "loop_num_blocks": self.loop_num_blocks,
                "mix_eps": self.mix_eps,
                "out_dtype": self.out_dtype,
            },
            "norms": [_export(n) for n in self.norms],
            "gates": [_export(g) for g in self.gates],
            "conv": _export(self.conv),
            "queries": producer.send(self.queries),
            "msg_queries": producer.send(self.msg_queries),
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        device = local_context["device"]

        def _import(child):
            return child["cls"].tp_import(local_context, child, plan) if child else None

        module = AttnResidual(
            config = None,
            **exported["kwargs"],
            norms = [_import(n) for n in exported["norms"]],
            gates = [_import(g) for g in exported["gates"]],
            conv = _import(exported["conv"]),
        )
        module.device = device
        module.queries = consumer.recv(exported["queries"], cuda = True)
        module.msg_queries = consumer.recv(exported["msg_queries"], cuda = True)
        module.load_local(device)
        return module
