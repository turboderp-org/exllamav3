from __future__ import annotations
from typing_extensions import override
import torch
import weakref

from ..cache import Cache
from ..model.config import no_default
from ..model.model import Model
from ..modules import RMSNorm, Attention, SlidingAttention, SWAState, GatedMLP
from ..modules.arch_specific.dflash import DFlashInputLayer
from ..modules.arch_specific.dflash2 import DFlash2Block, DFlash2DynConv, DFlash2Selector
from ..modules.attn import prepare_for_attn
from ..cache.recurrent_util import prepare_for_recurrence
from .dflash import DFlashConfig, dflash_update_kv_from_target
from ..util.tensor import get_for_device
from ..util.device_copy import to_device

# DFlash2 draft model: the DFlash encoder (fc + hidden_norm over the concatenated target taps)
# and SWA/GQA layers, with grouped dynamic convolutions around every attention/MLP sublayer and
# a top-k candidate selector in place of row-wise argmax.
#
# Conventions:
#   - Block input = [anchor, mask x (block_size-1)]; each remaining row predicts
#     its own position and the selector walks candidates starting from the anchor.
#   - Taps: reference reads HF hidden_states[target_layer_ids[i] + 1] = output
#     of target layer id  =>  tap_shift 0 (exl3 export index = layer output).
#   - Block attention direction: the checkpoint's "is_causal" decides whether block rows
#     see later rows (reference default: causal only on sliding-window layers); windowed
#     layers express it through (left, right) window bounds, see DFlashConfig.block_window.
#   - Draft cache ctx K/V come from the shared DFlash K/V update (fc+hidden_norm
#     projected tap stream); per-round writes at the new cache position overwrite
#     the transient noise-block K/V, reproducing the reference's crop semantics.
#   - Proposals are the greedy selector path (T-independent), verified by the
#     stock accept-while-match rule — trivially lossless at every temperature
#     (per-position output marginal equals the target distribution).


class DFlash2Config(DFlashConfig):

    arch_string = "DFlash2DraftModel"

    # Reference extract uses hidden_states[id + 1] == output of layer id
    tap_shift = 0

    def __init__(
        self,
        directory: str,
        model_classes: dict | None = None,
        **kwargs,
    ):
        super().__init__(
            directory,
            model_classes or {"text": DFlash2Model},
            **kwargs
        )

        self.conv_kernel_size = self.read_cfg(
            int, ["dflash_config->conv_kernel_size", "conv_kernel_size"], 2)
        self.conv_group_size = self.read_cfg(
            int, ["dflash_config->conv_group_size", "conv_group_size"], 16)
        self.selector_rank = self.read_cfg(
            int, ["dflash_config->selector_rank", "selector_rank"], no_default)
        self.selector_top_k = self.read_cfg(
            int, ["dflash_config->selector_top_k", "selector_top_k"], no_default)
        self.input_embedding_scale = float(self.read_cfg(
            [float, int], ["dflash_config->input_embedding_scale", "input_embedding_scale"], 1.0))
        self.output_multiplier = float(self.read_cfg(
            [float, int], ["dflash_config->output_multiplier", "output_multiplier"], 1.0))
        self.final_logit_softcapping = float(self.read_cfg(
            [float, int], ["dflash_config->final_logit_softcapping", "final_logit_softcapping"], 0.0))
        # Where the selector softcaps: on the unary logits before the pairwise correction is added (the
        # original DFlash2 release), or on the corrected score (Inkling-2-Mini-DFlash2). The walk is an argmax
        # and the softcap is monotonic, so "after_correction" walks the uncapped logits and caps confidence
        self.selector_softcap_mode = self.read_cfg(
            str, ["dflash_config->selector_softcap_mode", "selector_softcap_mode"], "before_correction")
        assert self.selector_softcap_mode in ("before_correction", "after_correction"), \
            "DFlash2 selector_softcap_mode must be before_correction or after_correction"
        assert 0 < self.conv_kernel_size <= self.block_size, \
            "DFlash2 conv_kernel_size must be positive and no larger than block_size"
        assert self.conv_group_size > 0 and self.hidden_size % self.conv_group_size == 0, \
            "DFlash2 hidden_size must be divisible by a positive conv_group_size"
        assert self.selector_rank > 0, \
            "DFlash2 selector_rank must be positive"
        assert 0 < self.selector_top_k <= self.vocab_size, \
            "DFlash2 selector_top_k must be between 1 and vocab_size"


class DFlash2Model(Model):
    config_class = DFlash2Config

    # Encoder tensor keys
    key_fc = "fc"
    key_fc_norm = "hidden_norm"

    def __init__(
        self,
        config: DFlash2Config,
        swa_full: bool = False,
        **kwargs
    ):
        super().__init__(config, **kwargs)
        self.swa_full = swa_full

        self.input_layer = DFlashInputLayer(
            config = config,
            key = self.key_fc,
            key_norm = self.key_fc_norm,
            hidden_size = config.hidden_size,
            target_state_size = config.hidden_size * len(config.target_layer_ids),
            mask_token_id = config.mask_token_id,
            rms_norm_eps = config.rms_norm_eps,
            native_draft_len = config.block_size,
            qmap = "target_hidden",
            input_embedding_scale = config.input_embedding_scale,
        )
        self.modules += [self.input_layer]

        self.first_block_idx = len(self.modules)
        self.attn_modules = []

        for idx in range(config.num_hidden_layers):
            window_left, window_right = config.block_window(idx)

            # Sliding-window layers keep a window ring per sequence (see DFlashModel); -swa_full
            # keeps the paged cache
            swa = config.layer_types[idx] == "sliding_attention" and not swa_full
            attn = (SlidingAttention if swa else Attention)(
                config = config,
                key = f"layers.{idx}.self_attn",
                layer_idx = idx,
                hidden_size = config.hidden_size,
                head_dim = config.head_dim,
                num_q_heads = config.num_q_heads,
                num_kv_heads = config.num_kv_heads,
                rope_settings = config.rope_settings,
                key_q = "q_proj",
                key_k = "k_proj",
                key_v = "v_proj",
                key_o = "o_proj",
                qmap = "block.attn",
                sliding_window = window_left,
                window_right = window_right,
                q_norm = RMSNorm(
                    config = config,
                    key = f"layers.{idx}.self_attn.q_norm",
                    rms_norm_eps = config.rms_norm_eps,
                ),
                k_norm = RMSNorm(
                    config = config,
                    key = f"layers.{idx}.self_attn.k_norm",
                    rms_norm_eps = config.rms_norm_eps,
                ),
                out_dtype = torch.float,
            )
            self.attn_modules.append(attn)

            def dynconv(name: str, qmap: str):
                return DFlash2DynConv(
                    config = config,
                    key = f"layers.{idx}.{name}",
                    hidden_size = config.hidden_size,
                    kernel_size = config.conv_kernel_size,
                    group_size = config.conv_group_size,
                    qmap = qmap,
                )

            self.modules += [
                DFlash2Block(
                    config = config,
                    key = f"layers.{idx}",
                    layer_idx = idx,
                    attn_norm = RMSNorm(
                        config = config,
                        key = f"layers.{idx}.input_layernorm",
                        rms_norm_eps = config.rms_norm_eps,
                    ),
                    attn = attn,
                    mlp_norm = RMSNorm(
                        config = config,
                        key = f"layers.{idx}.post_attention_layernorm",
                        rms_norm_eps = config.rms_norm_eps,
                    ),
                    mlp = GatedMLP(
                        config = config,
                        key = f"layers.{idx}.mlp",
                        hidden_size = config.hidden_size,
                        intermediate_size = config.intermediate_size,
                        key_up = "up_proj",
                        key_gate = "gate_proj",
                        key_down = "down_proj",
                        qmap = "block.mlp",
                        interm_dtype = torch.half,
                        out_dtype = torch.float,
                    ),
                    attn_conv = dynconv("attention_conv", "block.attn"),
                    mlp_conv = dynconv("mlp_conv", "block.mlp"),
                )
            ]

        self.last_kv_module_idx = len(self.modules) - 1

        self.selector = DFlash2Selector(
            config = config,
            key = "candidate_selector",
            vocab_size = config.vocab_size,
            hidden_size = config.hidden_size,
            rank = config.selector_rank,
            top_k = config.selector_top_k,
        )

        self.modules += [
            RMSNorm(
                config = config,
                key = f"norm",
                rms_norm_eps = config.rms_norm_eps,
                out_dtype = torch.half,
            ),
            # Identity in the module walk; part of the list so loading, autosplit and compilation
            # account for its tensors. sample_from_state runs its walk after the target's head
            self.selector,
        ]

        # Logits come from the attached target's head
        self.logit_layer_idx = None
        self.caps.update({
            "uncalibrated_quantize": True,
            "supports_tp": False,
            "attach_target": True,
            "dflash_draft": True,
            "default_draft_size": config.block_size - 1,
            "autosplit_load_fwd": False,
        })
        self.recurrent_state_cls = None
        if any(isinstance(m, SlidingAttention) for m in self.attn_modules):
            self.caps.update({
                "recurrent_states": True,
                "default_recurrent_checkpoint_interval": 2048,
            })
            self.recurrent_state_cls = SWAState

        self.attached_model = None

        self.draft_verifier_params.update({
            "export_state_layers": set(config.target_layer_ids),
        })


    def _resolve_target(self, target) -> tuple[dict, int]:
        if target.config.vocab_size != self.config.vocab_size:
            raise ValueError(
                f"DFlash2 vocabulary size {self.config.vocab_size} does not match "
                f"target vocabulary size {target.config.vocab_size}"
            )
        if target.config.hidden_size != self.config.hidden_size:
            raise ValueError(
                f"DFlash2 hidden size {self.config.hidden_size} does not match "
                f"target hidden size {target.config.hidden_size}"
            )
        if not 0 <= self.config.mask_token_id < target.config.vocab_size:
            raise ValueError("DFlash2 mask_token_id is outside the target vocabulary")
        if target.logit_layer_idx is None:
            raise ValueError("DFlash2 target has no compatible LM head")
        # A looped target runs some layers more than once. Targets defining loop_tap_exports
        # (Nanbeige) map 0-based virtual layer ids directly to (layer, instance) exports;
        # otherwise looped targets follow Inkling2's 1-based execution taps ending at final norm.
        loop_map = getattr(target.config, "loop_layer_map", None)
        visits = loop_map() if loop_map is not None else None
        verifier = {"export_state_layers": set(self.config.target_layer_ids)}
        embed_modules = 1
        if visits:
            loop_taps = getattr(target.config, "loop_tap_exports", None)
            if loop_taps is not None:
                exports = loop_taps(list(self.config.target_layer_ids))
                verifier = {"export_state_layers": set(exports)}
                embed_norm = target.modules[1] if len(target.modules) > 1 else None
                if isinstance(embed_norm, RMSNorm) and embed_norm.key.endswith("embed_norm"):
                    if getattr(target, "loaded_tp", False):
                        raise NotImplementedError("DFlash2: looped targets with embedding norm are not supported in TP mode")
                    embed_modules = 2
            else:
                from .inkling2_loop_mtp import inkling2_tap_exports
                norm = target.modules[target.logit_layer_idx - 1] if target.logit_layer_idx > 0 else None
                if not isinstance(norm, RMSNorm):
                    raise ValueError("DFlash2: the looped target has no final norm before its head")
                try:
                    exports = inkling2_tap_exports(visits, list(self.config.target_layer_ids))
                except AssertionError as e:
                    raise ValueError(str(e)) from e
                verifier = {
                    "export_state_layers": set(exports),
                    "export_state_norm_keys": {norm.key},
                }
                # The anchor and mask tokens enter as the target embeds them, through its embedding norm
                # (Inkling2LoopModel: Embedding, embed_norm, then the block-state expansion)
                embed_norm = target.modules[1] if len(target.modules) > 1 else None
                if not (isinstance(embed_norm, RMSNorm) and embed_norm.key.endswith("embed_norm")):
                    raise ValueError("DFlash2: the looped target has no embedding norm after its embedding table")
                if getattr(target, "loaded_tp", False):
                    raise NotImplementedError("DFlash2: looped targets with embedding norm are not supported in TP mode")
                embed_modules = 2
        elif any(not 0 <= layer_id < target.config.num_hidden_layers
                 for layer_id in self.config.target_layer_ids):
            raise ValueError("DFlash2 target_layer_ids contains a layer outside the target model")
        return verifier, embed_modules


    def verifier_params_for(self, target) -> dict:
        """Resolved draft_verifier_params for target (used by autosplit before attach_to runs)"""
        verifier, _ = self._resolve_target(target)
        return verifier


    def attach_to(self, target):
        # Built from defaults on every attach and installed only once validated, so attaching to another
        # target never keeps the previous one's taps or embedding modules
        verifier, embed_modules = self._resolve_target(target)
        self.draft_verifier_params.pop("export_state_norm_keys", None)
        self.draft_verifier_params.update(verifier)
        self.input_layer.embed_modules = embed_modules
        self.attached_model = weakref.ref(target)
        self.input_layer.attached_model = weakref.ref(target)


    def update_kv_from_target(
        self,
        target_hidden: list,
        cache: Cache,
        params: dict,
        lengths: list[int] = None,
    ):
        dflash_update_kv_from_target(self, target_hidden, cache, params, lengths)


    def sample_from_state(
        self,
        state: torch.Tensor,
        params: dict
    ) -> torch.Tensor:
        """Target lm_head over all block rows, then the selector walk over
        rows 1.. (rows predict their own position; row 0 is the anchor).
        Returns (bsz, block) ids [anchor, path...]; the generator crops the
        anchor. The selector is greedy; sampling remains lossless because the
        target verifier still samples normally and accepts only exact matches."""
        target = self.attached_model()
        dev = self.selector.device
        # The generator stages the block ids in pinned memory: upload without a host sync
        anchor = get_for_device(params, "dflash2_anchor_ids", dev)[:, -1]
        export_conf = params.get("export_draft_conf", False)
        cap = self.config.final_logit_softcapping or 0.0
        after = getattr(self.config, "selector_softcap_mode", "before_correction") == "after_correction"
        # One rule on every head path (dense, sparse, tensor-parallel): the drafter's softcap goes on the unary
        # logits before the selector's correction, or on the corrected score after it. The walk is an argmax and the
        # softcap monotonic, so "after_correction" walks uncapped logits and caps only the exported confidence (if
        # cap > 0). In "after_correction" or when cap > 0, a self-capping head (Inkling2) hands over raw logits so
        # they are capped at most once by the drafter's rule; in "before_correction" with cap == 0, the head's own
        # output is used as is
        raw = after or cap > 0.0
        topk_cap = 0.0 if after else cap
        lm = target.modules[target.logit_layer_idx] if getattr(target, "modules", None) else None
        # Targets like Muse Glimmer 1.5 fold output_multiplier (e.g. 1/sqrt(26) = 0.1961) into
        # target.lm_head.pre_scale and final_logit_softcapping into lm_head.softcap, whereas the
        # reference DFlash2 drafter calls bare target.lm_head (unscaled linear logits) and applies
        # any dflash_config output_multiplier / final_logit_softcapping itself. Bypass target
        # pre_scale whenever present so unary logits are never compressed or double-scaled relative
        # to the selector's pairwise dot product (and bypass target softcap alongside it).
        raw_unscaled = getattr(lm, "pre_scale", 1.0) != 1.0
        if raw_unscaled:
            raw = True
            head_params = {"head_raw_logits": True, "head_raw_unscaled": True}
        else:
            head_params = {"head_raw_logits": True} if raw else {}
        # The head's padding rows are not tokens (Inkling2 pads 200058 ids to 201024)
        vocab_size = getattr(target.config, "unpadded_vocab_size", None) or target.config.vocab_size
        ds = params.get("draft_sample")
        ds_kw = {"draft_sample": ds} if ds is not None else {}
        if target.loaded_tp:
            # Tensor-parallel target: each rank takes the selector's top-k over its vocabulary slice of
            # the head and the candidates are merged on the output device, so only k ids and scores per
            # row cross the ranks, never the logits. The drafter stays on one device
            staged = target.tp_producer.send(state[:, 1:].half())
            unary, cands = target.tp_dispatch_lm_head_topk(
                (staged, head_params), self.selector.top_k,
                scale = self.config.output_multiplier, softcap = topk_cap,
                vocab_size = vocab_size,
            )
            out, confidence = self.selector.walk_candidates(
                to_device(state[:, 1:], dev), to_device(unary, dev), to_device(cands, dev), anchor,
                return_confidence = export_conf, **ds_kw,
            )
            if ds is not None and "out_probs" in ds:
                params["draft_probs"] = ds.pop("out_probs")
            if export_conf:
                params["draft_conf"] = self._cap_conf(confidence, cap if after else 0.0)
            return out

        sh = getattr(lm, "sparse_head", None)
        flag = params.get("sparse_head") if sh is not None else None
        # A subset smaller than the selector's top-k would hand it empty candidate slots: dense until it grows
        if flag is True and sh.ready and sh.n_active >= self.selector.top_k:
            # Draft-only sparse vocabulary subset: its top-k candidates go through the same selector walk
            unary, cands = sh.topk(
                lm.prepare_for_device(state[:, 1:].half(), params), self.selector.top_k,
                scale = self.config.output_multiplier, softcap = topk_cap,
                head_softcap = not raw, head_pre_scale = not raw_unscaled, vocab_size = vocab_size,
            )
            if cands.shape[-1] == self.selector.top_k:
                out, confidence = self.selector.walk_candidates(
                    to_device(state[:, 1:], dev), to_device(unary, dev), to_device(cands, dev), anchor,
                    return_confidence = export_conf, **ds_kw,
                )
                if ds is not None and "out_probs" in ds:
                    params["draft_probs"] = ds.pop("out_probs")
                if export_conf:
                    params["draft_conf"] = self._cap_conf(confidence, cap if after else 0.0)
                return out
        lm_params = dict(params, **head_params) if raw else params
        logits = lm.prepare_for_device(state.half(), lm_params)
        logits = lm.forward(logits, lm_params)
        if flag == "probe":
            full_ids = torch.argmax(logits[:, 1:, :vocab_size], dim = -1)
            sparse_ids, _ = sh.argmax(lm.prepare_for_device(state[:, 1:].half(), params))
            sh.record_probe(full_ids, sparse_ids)
        # [anchor, path...] and [0, score...] straight from the selector, in the block layout
        # the generator consumes. The head's padded width, the output multiplier and the
        # softcap (Gemma-class targets) are handled inside the selector's top-k. The state
        # (draft's last block) and the logits (target's head) may sit on other devices than
        # the selector: to_device bounces pairs with a broken peer path through the host
        out, confidence = self.selector.walk_block(
            to_device(state[:, 1:], dev), to_device(logits[:, 1:], dev), anchor,
            return_confidence = export_conf,
            vocab_size = vocab_size,
            scale = self.config.output_multiplier,
            softcap = topk_cap,
            **ds_kw,
        )
        if ds is not None and "out_probs" in ds:
            params["draft_probs"] = ds.pop("out_probs")
        if export_conf:
            params["draft_conf"] = self._cap_conf(confidence, cap if after else 0.0)
        return out


    def sample_topk_from_state(
        self,
        state: torch.Tensor,
        params: dict,
        k: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Top-k drafter logits and token IDs per position for ZE reweighting & draft trees."""
        target = self.attached_model()
        lm = target.modules[target.logit_layer_idx] if getattr(target, "modules", None) else None
        cap = self.config.final_logit_softcapping or 0.0
        scale = float(getattr(self.config, "output_multiplier", 1.0) or 1.0)
        if getattr(lm, "pre_scale", 1.0) != 1.0:
            head_params = {"head_raw_logits": True, "head_raw_unscaled": True}
        elif cap > 0.0:
            head_params = {"head_raw_logits": True}
        else:
            head_params = {}
        if target.loaded_tp:
            vocab_size = getattr(target.config, "unpadded_vocab_size", None) or target.config.vocab_size
            staged = target.tp_producer.send(state.half())
            vals, ids = target.tp_dispatch_lm_head_topk(
                (staged, head_params), k,
                scale = scale, softcap = cap, vocab_size = vocab_size,
            )
            return vals.float(), ids
        lm_params = dict(params, **head_params) if head_params else params
        sel = getattr(self, "selector", None)
        from ..ext import exllamav3_ext as ext
        if sel is not None and ext.HAS_DFLASH2 and state.is_cuda and k in (8, 16, 32):
            logits = lm.forward(lm.prepare_for_device(state.half(), lm_params), lm_params)
            if logits.is_cuda and logits.stride(-1) == 1:
                vocab_size = getattr(target.config, "unpadded_vocab_size", None) or target.config.vocab_size
                bsz, rows = logits.shape[:2]
                tbuf = getattr(sel, "_topk_bufs", None)
                key = (bsz, rows, k, logits.device)
                if tbuf is None or tbuf[0] != key:
                    vals = torch.empty((bsz, rows, k), dtype = torch.float, device = logits.device)
                    ids = torch.empty((bsz, rows, k), dtype = torch.long, device = logits.device)
                    sel._topk_bufs = (key, vals, ids)
                else:
                    _, vals, ids = tbuf
                ext.dflash2_topk(logits, vocab_size, scale, cap, vals, ids)
                return vals, ids
        res = target.lm_head_topk(state.half(), lm_params, k = k)
        if res is None:
            return None
        vals, ids = res[0].float(), res[1]
        if scale != 1.0:
            vals = vals * scale
        if cap > 0.0:
            vals = torch.tanh(vals / cap) * cap
        return vals, ids


    @staticmethod
    def _cap_conf(confidence: torch.Tensor | None, cap: float) -> torch.Tensor | None:
        # The winning scores in the trained (softcapped) scale when the walk ran on uncapped logits
        if confidence is None or cap <= 0.0:
            return confidence
        return torch.tanh(confidence / cap) * cap


    def default_load_shape_dtype(self, chunk_size):
        return (1, 1), torch.long


    def default_load_params(self, max_chunk_size):
        return {}


    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        assert input_ids.shape[-1] == 1, \
            "DFlash2 expects one verified anchor token per draft block"
        params["dflash2_anchor_ids"] = input_ids
        # Block attention direction per the checkpoint (DFlashConfig.block_window): the kernel
        # flag is only needed when every layer is causal; windowed layers carry their own bounds
        params["causal"] = self.config.is_causal is True
        input_ids = prepare_for_attn(input_ids, params)
        if self.recurrent_state_cls is not None:
            prepare_for_recurrence(input_ids, params, self)
        return input_ids


    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        raise NotImplementedError()


    @classmethod
    @override
    def get_additional_compiled_tensors(cls, config: DFlash2Config) -> dict:
        # Encoder norm (stored in DFlashInputLayer under a key that doesn't match the fc module
        # prefix), conv base kernels and selector codebooks: raw tensors outside any Linear
        tensors = dict(config.stc.list_tensors(prefix = cls.key_fc_norm))
        tensors.update(config.stc.list_tensors(prefix = "candidate_selector"))
        for idx in range(config.num_hidden_layers):
            for conv in ("attention_conv", "mlp_conv"):
                tensors.update(config.stc.list_tensors(
                    prefix = f"layers.{idx}.{conv}.base_kernel"))
        return tensors
