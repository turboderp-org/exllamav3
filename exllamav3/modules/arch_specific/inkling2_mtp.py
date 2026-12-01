from __future__ import annotations
from typing_extensions import override
import torch
import torch.nn.functional as F
from .. import Module, RMSNorm
from ...model.config import Config
from ...util.device_copy import to_device
from ...ext import exllamav3_ext as ext

"""
Modules of the Inkling 2 block drafter (the "mtp" component, architecture/inkling2_loop_mtp.py). Reference:
vLLM models/inkling2/nvidia/dspark.py.
"""


class Inkling2DraftInput(Module):
    """
    Both inputs of the drafter.

    The block (forward): the anchor token's embedding as the target normalizes it, then the learned mask
    vector on the remaining positions.

    The context (context): every consumer of the target's tap states takes its own mix of them, softmax
    weights over the taps (a row of fuse_weight) followed by its own norm. The consumers are the draft
    layers, in order, and last the head.
    """

    def __init__(
        self,
        config: Config,
        key: str,
        key_fuse: str,
        norm_keys: list[str],
        block_size: int,
        rms_norm_eps: float,
        embed_modules: int = 1,
        out_dtype: torch.dtype | None = torch.float,
    ):
        super().__init__(config, key, None)
        self.module_name = "Inkling2DraftInput"
        self.key_fuse = key_fuse
        self.block_size = block_size
        self.out_dtype = out_dtype
        # Leading modules of the target that make its input embedding (embedding table, embedding norm)
        self.embed_modules = embed_modules

        self.norms = [
            RMSNorm(config = config, key = k, rms_norm_eps = rms_norm_eps, out_dtype = torch.half)
            for k in norm_keys
        ]
        for norm in self.norms:
            self.register_submodule(norm)

        self.mask = None
        self.fuse = None
        self.alpha = None

        # Populated by attach_to()
        self.attached_model = None

        self.caps.update({"x_cpu": True})


    @override
    def optimizer_targets(self):
        return []


    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        self.mask = stc.get_tensor(self.key, device, float2half = True, allow_bf16 = True, no_defer = True).view(-1)
        self.fuse = stc.get_tensor(self.key_fuse, device, allow_bf16 = True, no_defer = True)
        assert self.fuse.shape[0] == len(self.norms), "Inkling2 drafter: one row of tap weights per consumer"
        self.alpha = torch.softmax(self.fuse.float(), dim = -1)


    @override
    def unload(self):
        super().unload()
        self.mask = None
        self.fuse = None
        self.alpha = None


    @override
    def weights_numel(self):
        return super().weights_numel() + (self.mask.numel() if self.mask is not None else 0)


    @override
    def get_tensors(self):
        if self.mask is None:
            return {}
        return {self.key: self.mask.contiguous(), self.key_fuse: self.fuse.contiguous()}


    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        return x


    def context(self, taps: torch.Tensor, consumer: int) -> torch.Tensor:
        """
        taps (.., num_taps, hidden) -> the consumer's normalized mix (.., hidden), half
        """
        taps = to_device(taps, self.device)
        mixed = (taps.float() * self.alpha[consumer].view(-1, 1)).sum(dim = -2)
        return self.norms[consumer].forward(mixed, {}, out_dtype = torch.half)


    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ):
        bsz, seqlen = x.shape
        assert seqlen == 1, "Inkling2 drafter: one anchor token per block"
        p = {}
        # A tensor-parallel target keeps its modules in its ranks. The embedding modules are whole on each of
        # them, and the output device's run in this process
        target = self.attached_model()
        modules = target.tp_output_rank_modules() if target.loaded_tp else target.modules
        for m in modules[:self.embed_modules]:
            x = m.forward(m.prepare_for_device(x, p), p)
        x = to_device(x, self.device).to(self.out_dtype)
        mask = self.mask.to(x.dtype).view(1, 1, -1).expand(bsz, self.block_size - 1, -1)
        return torch.cat((x, mask), dim = 1)


class Inkling2MarkovHead(Module):
    """
    Recurrent correction of the drafter's block, one step per drafted position, left to right. A step reads
    its state, the embedding of the token before the position (the anchor, then each drafted token), the
    block's hidden state at the position and the head's own mix of the target taps at the last committed
    position; it returns the next state and a correction of the hidden state, which then goes through the
    target's output head:

        gate, cand, out = rnn_proj([state, w1[previous token], hidden, taps])
        state           = sigmoid(gate) * state + (1 - sigmoid(gate)) * tanh(cand)
        hidden         += hidden_out(tanh(out))

    The state starts at zero for every block. The head is small and stays unquantized; an identity in the
    module walk, so that loading, device placement and compilation account for its tensors.

    A walk on a CUDA device runs each step as one call (walk_step, ext.markov_head_step), or all of them as one
    when the tokens come from a sparse output head (walk_sparse); step is the same in torch.
    """

    def __init__(
        self,
        config: Config,
        key: str,
        hidden_size: int,
        rank: int,
    ):
        super().__init__(config, key, None)
        self.module_name = "Inkling2MarkovHead"
        self.hidden_size = hidden_size
        self.rank = rank
        self.w1 = None
        self.w_step = None
        self.w_block = None
        self.b_rnn = None
        self.w_out = None
        self.b_out = None
        self._numel = 0


    @override
    def optimizer_targets(self):
        return []


    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc

        def get(name: str):
            return stc.get_tensor(f"{self.key}.{name}", device, float2half = True, allow_bf16 = True, no_defer = True)

        r, d = self.rank, self.hidden_size
        # Half precision like the rest of the head (the step kernel reads its rows as such)
        self.w1 = get("markov_w1.weight").half()
        rnn = get("rnn_proj.weight").float()
        assert rnn.shape == (3 * r, 2 * r + 2 * d), "Inkling2 drafter: unexpected rnn_proj shape"
        # Columns [state, previous token] change with every step, [hidden, taps] are known for the whole block
        self.w_step = rnn[:, : 2 * r].contiguous()
        self.w_block = rnn[:, 2 * r :].contiguous()
        self.b_rnn = get("rnn_proj.bias").float()
        self.w_out = get("hidden_out.weight").float()
        self.b_out = get("hidden_out.bias").float()
        self._numel = self.w1.numel() + rnn.numel() + self.b_rnn.numel() + self.w_out.numel() + self.b_out.numel()


    @override
    def unload(self):
        super().unload()
        self.w1 = self.w_step = self.w_block = self.b_rnn = self.w_out = self.b_out = None


    @override
    def weights_numel(self):
        return self._numel


    @override
    def get_tensors(self):
        if self.w1 is None:
            return {}
        return {
            f"{self.key}.markov_w1.weight": self.w1.contiguous(),
            f"{self.key}.rnn_proj.weight": torch.cat((self.w_step, self.w_block), dim = -1).half(),
            f"{self.key}.rnn_proj.bias": self.b_rnn.half(),
            f"{self.key}.hidden_out.weight": self.w_out.half(),
            f"{self.key}.hidden_out.bias": self.b_out.half(),
        }


    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        return x


    def block_terms(self, hidden: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
        """
        hidden (bsz, steps, hidden), taps (bsz, hidden) -> the part of rnn_proj that does not change between
        the steps, with its bias, (bsz, steps, 3 * rank) fp32
        """
        x = torch.cat((hidden.float(), taps.float().unsqueeze(1).expand_as(hidden)), dim = -1)
        return F.linear(x, self.w_block, self.b_rnn)


    def step(self, state: torch.Tensor, prev_ids: torch.Tensor, terms: torch.Tensor) -> tuple:
        """
        state (bsz, rank) fp32, prev_ids (bsz,), terms (bsz, 3 * rank): one position of block_terms
        -> next state, correction of the hidden state (bsz, hidden) fp32
        """
        x = torch.cat((state, self.w1[prev_ids].float()), dim = -1)
        gate, cand, out = torch.addmm(terms, x, self.w_step.T).chunk(3, dim = -1)
        gate = torch.sigmoid(gate)
        state = gate * state + (1.0 - gate) * torch.tanh(cand)
        return state, F.linear(torch.tanh(out), self.w_out, self.b_out)


    def walk_step(self, state: torch.Tensor, prev_ids: torch.Tensor, terms: torch.Tensor, hidden: torch.Tensor,
                  scratch: torch.Tensor, out: torch.Tensor):
        """
        One step on the device, for contiguous tensors: state (bsz, rank) fp32 is updated in place, prev_ids
        (bsz,) int64, terms (bsz, 3 * rank) fp32, hidden (bsz, hidden) fp32 the block's state at the position,
        scratch (bsz, 3 * rank) fp32 -> out (bsz, hidden) half, the corrected hidden state
        """
        ext.markov_head_step(state, prev_ids, terms, hidden, self.w1, self.w_step, self.w_out, self.b_out, scratch, out)


    def walk_sparse(self, anchor: torch.Tensor, terms: torch.Tensor, hidden: torch.Tensor, sparse_head) -> tuple | None:
        """
        The whole walk on the device, greedy through a sparse output head (modules/sparse_head.py): anchor
        (bsz,) int64, terms (steps, bsz, 3 * rank) and hidden (steps, bsz, hidden) fp32, contiguous
        -> ids (steps + 1, bsz) starting with the anchors, the winning logit per step (steps, bsz); None when
        the sparse head's kernel does not take a step of this shape
        """
        steps, bsz = hidden.shape[:2]
        dev = hidden.device
        args = sparse_head.fused_args(bsz) if torch.device(sparse_head.device) == dev else None
        if args is None or sparse_head.k < self.hidden_size:
            return None
        ids = torch.empty((steps + 1, bsz), dtype = torch.long, device = dev)
        ids[0] = anchor
        state = torch.zeros((bsz, self.rank), dtype = torch.float, device = dev)
        scratch = torch.empty((bsz, 3 * self.rank), dtype = torch.float, device = dev)
        # The sparse head's input width: zero past this head's
        make = torch.zeros if sparse_head.k > self.hidden_size else torch.empty
        out = make((steps, bsz, sparse_head.k), dtype = torch.half, device = dev)
        conf = torch.empty((steps, bsz), dtype = torch.float, device = dev)
        ext.markov_head_walk(
            state, ids, terms, hidden, self.w1, self.w_step, self.w_out, self.b_out, scratch, out, conf, *args
        )
        return ids, conf
