from __future__ import annotations
from typing_extensions import override
import weakref
import torch

from ..model.model import Model
from ..modules import RMSNorm, Embedding, Linear
from ..modules.arch_specific.qwen3_5_mtp import Qwen3_5MTPInputLayer
from ..modules.attn import prepare_for_attn

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .nemochonk import NemoChonkConfig


class NemoChonkMTPModel(Model):
    """
    MTP (multi-token prediction) draft head for NemoChonk / Mistral 5:
      - Input combine: fc(cat([pre_fc_norm_embedding(embed(ids)), pre_fc_norm_hidden(target_hidden)], dim=-1))
        consuming the trunk's post-final-norm hidden state (matching Mistral's MistralLarge5MTP reference).
      - Single-stream decoder block(s): NoPE Sparse MQA + DSA Lightning Indexer + Latent Shortcut MoE
        (no wide residual connections, no recurrent state).
      - Final RMSNorm feeding the target's shared lm_head (and looping directly into subsequent draft steps).
    """

    def __init__(
        self,
        config: NemoChonkConfig,
        **kwargs,
    ):
        super().__init__(config, **kwargs)
        assert config.mtp_num_hidden_layers > 0, "Checkpoint does not contain MTP layers (mtp_num_hidden_layers == 0)"

        # Reuse Qwen3_5MTPInputLayer with constant_bias=0.0 (standard RMSNorm): exact same
        # [norm_e(embed), norm_h(hidden)] -> fc combine math as MistralLarge5MTP.
        self.input_layer = Qwen3_5MTPInputLayer(
            config = config,
            key = "mtp",
            key_pre_fc_norm_hidden = "mtp.pre_fc_norm_hidden",
            key_pre_fc_norm_embedding = "mtp.pre_fc_norm_embedding",
            key_fc = "mtp.fc",
            hidden_size = config.hidden_size,
            rms_norm_eps = config.rms_norm_eps,
            native_draft_len = config.mtp_depth,
            out_dtype = torch.float,
            qbits_key = "mtp_bits",
            constant_bias = 0.0,
        )
        self.modules = [self.input_layer]
        self.first_block_idx = len(self.modules)

        from .nemochonk import nemochonk_block
        ffn_type = "moe" if config.mtp_is_moe else "dense"
        for idx in range(config.mtp_num_hidden_layers):
            self.modules.append(
                nemochonk_block(
                    config = config,
                    key = f"mtp.layers.{idx}",
                    layer_idx = idx,
                    mixer_type = "sparse_mqa",
                    ffn_type = ffn_type,
                    single_stream = True,
                    qbits_key = "mtp_bits",
                )
            )

        self.last_kv_module_idx = len(self.modules) - 1

        self.final_norm = RMSNorm(
            config = config,
            key = "mtp.norm",
            rms_norm_eps = config.rms_norm_eps,
            out_dtype = torch.half,
        )
        self.modules.append(self.final_norm)

        self.caps.update({
            "supports_tp": False,
            "attach_target": True,
            "mtp_draft": True,
            "default_draft_size": config.mtp_depth,
            "autosplit_load_fwd": False,
        })
        self.calibration_all_experts = config.mtp_is_moe

        self.target_embed = None
        self.target_lm_head = None
        self.attached_model = None

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        return prepare_for_attn(input_ids, params)

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        raise NotImplementedError("MTP draft model does not have its own chat template")

    def attach_to(self, target):
        """Bind to target model: share embed_tokens / lm_head and export post-final-norm hidden state."""
        self.input_layer.attached_model = weakref.ref(target)
        self.attached_model = weakref.ref(target)

        target_embed = None
        for m in target.modules:
            if isinstance(m, Embedding):
                target_embed = m
                break
        assert target_embed is not None, "Could not locate target's Embedding module"
        self.target_embed = weakref.ref(target_embed)

        assert isinstance(target.modules[-1], Linear), "Expected Linear lm_head as last target module"
        self.target_lm_head = weakref.ref(target.modules[-1])

        target_norm = target.modules[target.logit_layer_idx - 1]
        assert isinstance(target_norm, RMSNorm), "Expected target final RMSNorm immediately before lm_head"
        self.draft_verifier_params.update({
            "export_state_norm_keys": {target_norm.key},
        })

    def default_load_shape_dtype(self, chunk_size):
        return (1, 1), torch.long

    def default_load_params(self, max_chunk_size):
        return {}

    def sample_from_state(self, state: torch.Tensor, params: dict) -> torch.Tensor:
        return self.attached_model().lm_head_argmax(state, params)
