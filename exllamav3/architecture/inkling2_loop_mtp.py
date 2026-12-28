from __future__ import annotations
from types import SimpleNamespace
from typing_extensions import override
import torch
import weakref

from ..cache import Cache
from ..cache.recurrent_util import prepare_for_recurrence
from ..constants import PAGE_SIZE
from ..model.config import Config, no_default
from ..model.model import Model
from ..modules import RMSNorm, TransformerBlock, Attention, SlidingAttention, SWAState, GatedMLP, Linear
from ..modules.arch_specific.inkling2_mtp import Inkling2DraftInput, Inkling2MarkovHead
from ..modules.attn import prepare_for_attn
from ..util.device_copy import to_device
from ..util.file import read_dict
from ..util.rope import RopeSettings, RopeStyle
from ..util.tensor import get_for_device
from .dflash import dflash_update_kv_from_target

# Inkling 2 draft head (mtp.safetensors): a block drafter of the DFlash family with a recurrent output head.
# Reference: vLLM models/inkling2/nvidia/dspark.py and models/inkling2/speculator.py.
#
# - One forward drafts a block: the last committed token (anchor) and block_size - 1 mask positions, which
#   attend to each other in both directions and to a context derived from the target
# - The context is the target's state at a few points of its forward (taps), taken for every committed
#   position. Each draft layer mixes the taps with its own weights and norm and projects the mix to keys and
#   values with projections it keeps for the context alone (the block's own keys and values use the regular
#   ones). The context lives in the drafter's cache at the target's positions, written from the target's
#   states after every forward (update_kv_from_target), never by the drafter's own forward
# - Local layers see the window before the block and the block, the others the whole context
# - The block's output goes through a recurrent head, position by position (Inkling2MarkovHead), and the
#   target's output head


def read_inkling2_mtp_config(config: Config, visits: list[int], key_prefix: str = ""):
    """
    The drafter's settings, or None when the directory does not carry its tensors. visits: the target's
    layer index for every layer execution, in order
    """
    config_dict = config.read_cfg(dict, "mtp_config", None)
    if config_dict is None or not config.stc.has_tensor(f"{key_prefix}mask_embed"):
        return None
    m = SimpleNamespace(**{
        k: read_dict(config_dict, t, k, no_default)
        for k, t in [
            ("hidden_size", int),
            ("num_hidden_layers", int),
            ("num_attention_heads", int),
            ("num_key_value_heads", int),
            ("head_dim", int),
            ("intermediate_size", int),
            ("rms_norm_eps", float),
            ("local_layer_ids", list),
            ("sliding_window_size", int),
            ("block_size", int),
            ("markov_rank", int),
            ("target_layer_ids", list),
        ]
    })
    m.rope_theta = read_dict(config_dict, float, "rope_theta", 10000.0)
    assert m.hidden_size == config.hidden_size, "Inkling2 drafter: hidden size differs from the target's"
    assert read_dict(config_dict, str, "markov_head_type", "rnn_hidden") == "rnn_hidden", \
        "Inkling2 drafter: only the rnn_hidden head is implemented"
    assert not read_dict(config_dict, bool, "q_bias", False) and not read_dict(config_dict, bool, "o_bias", False), \
        "Inkling2 drafter: expected projections without bias"

    m.export_layers = inkling2_tap_exports(visits, m.target_layer_ids)
    return m


def inkling2_tap_exports(visits: list[int], ids: list[int]) -> list[tuple[int, int]]:
    """
    The (layer, instance) exports for a drafter's target_layer_ids on an Inkling2 target, all but the last tap,
    which is the final norm's output. Shared by the built-in head and DFlash2 drafters, which count taps alike.
    The reference counts layer executions: tap v is the running state before execution v, and the number of
    executions stands for the output of the final norm, which has to be the last tap. Here a layer exports the
    state it hands on, so tap v is the export of execution v - 1
    """
    assert ids == sorted(set(ids)) and len(ids) >= 2 and ids[-1] == len(visits) and ids[0] >= 1, \
        "Inkling2 drafter: target_layer_ids must be ascending layer executions, the last one the final output"
    exports = []
    for v in ids[:-1]:
        assert visits[:v].count(visits[v]) == 0 or visits[v - 1] == visits[v] - 1, \
            "Inkling2 drafter: a tap at the start of a repeated pass is not implemented"
        exports.append((visits[v - 1], visits[:v - 1].count(visits[v - 1])))
    return exports


class Inkling2DraftModel(Model):

    def __init__(
        self,
        config: Config,
        key_prefix: str = "",
        target_key_prefix: str = "model.llm",
        swa_full: bool = False,
        **kwargs
    ):
        super().__init__(config, **kwargs)
        self.swa_full = swa_full
        m = config.mtp
        dim = m.hidden_size
        kp = key_prefix
        self.block_size = m.block_size

        rope_settings = RopeSettings(
            head_dim = m.head_dim,
            rope_theta = m.rope_theta,
            rope_style = RopeStyle.NEOX,
        )

        def norm(key: str, **args):
            return RMSNorm(config = config, key = key, rms_norm_eps = m.rms_norm_eps, **args)

        self.input_layer = Inkling2DraftInput(
            config = config,
            key = f"{kp}mask_embed",
            key_fuse = f"{kp}fuse_weight",
            norm_keys = [f"{kp}layers.{idx}.dflare_norm" for idx in range(m.num_hidden_layers)] +
                        [f"{kp}markov_head.dflare_norm"],
            block_size = m.block_size,
            rms_norm_eps = m.rms_norm_eps,
            # The target's embedding table and embedding norm
            embed_modules = 2,
        )
        self.modules += [self.input_layer]

        self.first_block_idx = len(self.modules)
        self.attn_modules = []

        for idx in range(m.num_hidden_layers):
            lk = f"{kp}layers.{idx}"
            local = idx in m.local_layer_ids

            # A local layer's keys start sliding_window_size positions before the block, for every query of
            # the block. The kernels count the window from each query, so the window is as wide as the last
            # query needs (the earlier ones see up to block_size - 1 keys more), and reaches as far ahead
            window = m.sliding_window_size + m.block_size - 1 if local else -1

            # Local layers keep a window ring per sequence (a recurrent state, stashed with the target's
            # checkpoints) instead of a context-sized paged cache; -swa_full keeps the paged cache
            attn = (SlidingAttention if local and not swa_full else Attention)(
                config = config,
                key = f"{lk}.self_attn",
                layer_idx = idx,
                hidden_size = dim,
                head_dim = m.head_dim,
                num_q_heads = m.num_attention_heads,
                num_kv_heads = m.num_key_value_heads,
                rope_settings = rope_settings,
                key_q = "q_proj",
                key_k = "k_proj",
                key_v = "v_proj",
                key_o = "o_proj",
                qmap = "block.attn",
                qbits_key = "mtp_bits",
                sliding_window = window,
                window_right = max(window, 0),
                q_norm = norm(f"{lk}.self_attn.q_norm"),
                k_norm = norm(f"{lk}.self_attn.k_norm"),
                out_dtype = torch.float,
                select_hq_bits = 2,
            )

            # Projections and key norm of the context (dflash_update_kv_from_target)
            def ctx_proj(name: str):
                return Linear(
                    config = config,
                    key = f"{lk}.self_attn.{name}",
                    in_features = dim,
                    out_features = m.num_key_value_heads * m.head_dim,
                    qmap = "block.attn.ctx",
                    qbits_key = "mtp_bits",
                    out_dtype = torch.half,
                    select_hq_bits = 2,
                )
            attn.k_proj_ctx = ctx_proj("k_proj_ctx")
            attn.v_proj_ctx = ctx_proj("v_proj_ctx")
            attn.k_norm_ctx = norm(f"{lk}.self_attn.k_norm_ctx")
            for sub in (attn.k_proj_ctx, attn.v_proj_ctx, attn.k_norm_ctx):
                attn.register_submodule(sub)
            self.attn_modules.append(attn)

            self.modules += [
                TransformerBlock(
                    config = config,
                    key = lk,
                    layer_idx = idx,
                    attn_norm = norm(f"{lk}.input_layernorm"),
                    attn = attn,
                    mlp_norm = norm(f"{lk}.post_attention_layernorm"),
                    mlp = GatedMLP(
                        config = config,
                        key = f"{lk}.mlp",
                        hidden_size = dim,
                        intermediate_size = m.intermediate_size,
                        key_up = "up_proj",
                        key_gate = "gate_proj",
                        key_down = "down_proj",
                        qmap = "block.mlp",
                        qbits_key = "mtp_bits",
                        interm_dtype = torch.half,
                        out_dtype = torch.float,
                        select_hq_bits = 1,
                    ),
                )
            ]

        self.last_kv_module_idx = len(self.modules) - 1

        self.head = Inkling2MarkovHead(
            config = config,
            key = f"{kp}markov_head",
            hidden_size = dim,
            rank = m.markov_rank,
        )
        self.modules += [
            norm(f"{kp}norm", out_dtype = torch.half),
            # Identity in the module walk; sample_from_state runs its steps
            self.head,
        ]

        # Logits come from the attached target's head
        self.logit_layer_idx = None
        self.caps.update({
            "uncalibrated_quantize": True,
            "supports_tp": False,
            "attach_target": True,
            "dflash_draft": True,
            "default_draft_size": m.block_size - 1,
            "autosplit_load_fwd": False,
        })
        self.recurrent_state_cls = None
        if any(isinstance(a, SlidingAttention) for a in self.attn_modules):
            self.caps.update({
                "recurrent_states": True,
                "default_recurrent_checkpoint_interval": 2048,
            })
            self.recurrent_state_cls = SWAState

        self.attached_model = None

        # The head's mix of the taps at each sequence's last committed position, kept per cache page: the
        # page that holds the position belongs to that sequence alone, or to sequences that are equal up to
        # it. Written with the context, read when the head runs
        self.committed = None

        self.draft_verifier_params.update({
            "export_state_layers": set(m.export_layers),
            "export_state_norm_keys": {f"{target_key_prefix}.norm"},
        })


    def attach_to(self, target):
        if target.logit_layer_idx is None:
            raise ValueError("Inkling2 drafter: the target has no output head")
        self.attached_model = weakref.ref(target)
        self.input_layer.attached_model = weakref.ref(target)


    @override
    def unload(self):
        self.committed = None
        super().unload()


    def layer_context(self, idx: int, taps: torch.Tensor) -> torch.Tensor:
        return self.input_layer.context(taps, idx)


    def update_kv_from_target(
        self,
        target_hidden: list,
        cache: Cache,
        params: dict,
        lengths: list[int] = None,
    ):
        dflash_update_kv_from_target(self, target_hidden, cache, params, lengths)

        # The head's context: the taps at the last position each row committed
        taps = params["target_hidden_cc"]
        n = taps.shape[1]
        num_pages = cache.max_num_tokens // PAGE_SIZE
        if self.committed is None or self.committed.shape[0] != num_pages:
            self.committed = torch.zeros((num_pages, taps.shape[-1]), dtype = torch.half, device = self.head.device)
        seqlens = params["cache_seqlens"].tolist()
        block_table = params["block_table"]
        rows, last, pages = [], [], []
        for i, pos in enumerate(seqlens):
            length = n if lengths is None else min(lengths[i], n)
            if length <= 0:
                continue
            rows.append(i)
            last.append(length - 1)
            pages.append(int(block_table[i, (pos + length - 1) // PAGE_SIZE]))
        if rows:
            taps = taps[rows, last]
            self.committed[pages] = to_device(self.input_layer.context(taps, -1), self.committed.device)


    def sample_from_state(
        self,
        state: torch.Tensor,
        params: dict
    ) -> torch.Tensor:
        """
        The head's walk over the block's rows 1.. (a row predicts the token at its own position; row 0 is the
        anchor), each step through the target's output head. Returns (bsz, block) ids [anchor, drafted...];
        the generator crops the anchor. Greedy: the target's verification samples as usual and accepts exact
        matches.
        """
        target = self.attached_model()
        head = self.head
        dev = head.device
        hidden = to_device(state[:, 1:], dev).float()
        bsz, steps, _ = hidden.shape
        anchor = get_for_device(params, "draft_anchor_ids", dev)[:, -1]

        # Each row's last committed position is the one before its block
        seqlens = params["cache_seqlens"].tolist()
        block_table = params["block_table"]
        if self.committed is None:
            taps = hidden.new_zeros((bsz, hidden.shape[-1]))
        else:
            pages = [int(block_table[i, max(pos - 1, 0) // PAGE_SIZE]) for i, pos in enumerate(seqlens[:bsz])]
            # (one row: a view, where a list would be uploaded as an index)
            taps = self.committed[pages[0]].unsqueeze(0) if bsz == 1 else self.committed[pages]

        terms = head.block_terms(hidden, taps)
        export_conf = params.get("export_draft_conf", False)
        on_device = hidden.is_cuda
        if on_device:
            # Step-major, so that each step's rows are contiguous; one output row set per step
            terms, hidden = terms.transpose(0, 1).contiguous(), hidden.transpose(0, 1).contiguous()

            # Tokens from the target's sparse head, as lm_head_argmax would take them: the walk is one call
            sh = None if target.loaded_tp else target.modules[target.logit_layer_idx].sparse_head
            if sh is not None and params.get("sparse_head") is True and sh.ready and params.get("draft_sample") is None:
                walked = head.walk_sparse(anchor.contiguous(), terms, hidden, sh)
                if walked is not None:
                    ids, conf = walked
                    if export_conf:
                        params["draft_conf"] = torch.cat((conf.new_zeros((1, bsz)), conf)).T.contiguous()
                    return ids.T.contiguous()

            scratch = torch.empty_like(terms[0])
            corrected_all = torch.empty(hidden.shape, dtype = torch.half, device = dev)

        rnn_state = hidden.new_zeros((bsz, head.rank))
        prev = anchor
        ids = [anchor]
        conf = [hidden.new_zeros((bsz,))]
        prob_cols = []
        for i in range(steps):
            if on_device:
                head.walk_step(rnn_state, prev.contiguous(), terms[i], hidden[i], scratch, corrected_all[i])
                corrected = corrected_all[i].unsqueeze(1)
            else:
                rnn_state, correction = head.step(rnn_state, prev, terms[:, i])
                corrected = (hidden[:, i] + correction).half().unsqueeze(1)
            prev = to_device(target.lm_head_argmax(corrected, params), dev)[:, 0]
            dp = params.pop("draft_probs", None)
            if dp is not None:
                prob_cols.append(dp)
            ids.append(prev)
            if export_conf:
                conf.append(to_device(params["draft_conf"], dev).float()[:, 0])
        if prob_cols:
            params["draft_probs"] = (
                torch.cat([c for c, _ in prob_cols], dim = 1),
                torch.cat([p for _, p in prob_cols], dim = 1),
            )
        if export_conf:
            params["draft_conf"] = torch.stack(conf, dim = 1)
        return torch.stack(ids, dim = 1)


    def default_load_shape_dtype(self, chunk_size):
        return (1, 1), torch.long


    def default_load_params(self, max_chunk_size):
        return {}


    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        assert input_ids.shape[-1] == 1, "Inkling2 drafter: one committed anchor token per block"
        params["draft_anchor_ids"] = input_ids
        # The block attends in both directions; the local layers carry their own bounds
        params["causal"] = False
        input_ids = prepare_for_attn(input_ids, params)
        if self.recurrent_state_cls is not None:
            prepare_for_recurrence(input_ids, params, self)
        return input_ids


    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        raise NotImplementedError()


    @staticmethod
    @override
    def get_additional_compiled_tensors(config: Config) -> dict:
        # Outside every module's key prefix
        return config.stc.list_tensors(prefix = "fuse_weight")
