from __future__ import annotations
from typing_extensions import override
import torch
import weakref

from ..model.config import Config, no_default
from ..model.model import Model
from ..util.rope import RopeStyle
from ..modules import RMSNorm, Embedding, TransformerBlock, Attention, GatedMLP, Linear
from ..modules.arch_specific.qwen3_5_mtp import Qwen3_5MTPInputLayer
from ..modules.attn import prepare_for_attn

"""
EAGLE-1 draft heads (standalone checkpoint, Llama-style layers): fc(cat(embed(ids), target_hidden)) -> decoder
layers -> target's lm_head. Driven through the MTP drafting path. Llama EAGLE heads drop layer 0's input norm and
have no final norm; Mistral's keep both. Convert with util/convert_eagle.py, which records the layer-0 norm in
config.json (eagle_first_input_norm); the final norm is used when the checkpoint has one.
"""


class EagleConfig(Config):
    arch_string = "EagleLlamaForCausalLM"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            {"text": EagleModel},
            **kwargs
        )

        # Attention params
        self.head_dim = self.read_cfg(int, "head_dim", None)
        self.hidden_size = self.read_cfg(int, "hidden_size", no_default)
        self.num_q_heads = self.read_cfg(int, "num_attention_heads", no_default)
        self.num_kv_heads = self.read_cfg(int, "num_key_value_heads", self.num_q_heads)

        if not self.head_dim:
            self.head_dim = self.hidden_size // self.num_q_heads

        # MLP params
        self.assert_cfg(str, "hidden_act", "silu", True)
        self.intermediate_size = self.read_cfg(int, "intermediate_size", no_default)

        # Norms
        self.rms_norm_eps = self.read_cfg(float, "rms_norm_eps", no_default)
        self.first_input_norm = self.read_cfg(bool, "eagle_first_input_norm", False)
        self.final_norm = self.stc.has_tensor("norm.weight")

        # Layers
        self.num_hidden_layers = self.read_cfg(int, "num_hidden_layers", no_default)

        # RoPE
        self.rope_settings = self.read_rope_settings_default(RopeStyle.NEOX)


class EagleModel(Model):
    config_class = EagleConfig

    def __init__(
        self,
        config: EagleConfig,
        **kwargs
    ):
        super().__init__(config, **kwargs)

        self.input_layer = Qwen3_5MTPInputLayer(
            config = config,
            key = "input",
            key_pre_fc_norm_hidden = None,
            key_pre_fc_norm_embedding = None,
            key_fc = "fc",
            hidden_size = config.hidden_size,
            rms_norm_eps = config.rms_norm_eps,
            native_draft_len = 1,
            out_dtype = torch.float,
            qbits_key = "bits",
        )
        self.modules = [self.input_layer]

        self.first_block_idx = len(self.modules)

        self.modules += [
            TransformerBlock(
                config = config,
                key = f"layers.{idx}",
                layer_idx = idx,
                attn_norm = RMSNorm(
                    config = config,
                    key = f"layers.{idx}.input_layernorm",
                    rms_norm_eps = config.rms_norm_eps,
                ) if idx or config.first_input_norm else None,
                attn = Attention(
                    config = config,
                    key = f"layers.{idx}.self_attn",
                    layer_idx = idx,
                    hidden_size = config.hidden_size,
                    head_dim = config.head_dim,
                    num_q_heads = config.num_q_heads,
                    num_kv_heads = config.num_kv_heads,
                    rope_settings = config.rope_settings,
                    sm_scale = None,
                    key_q = "q_proj",
                    key_k = "k_proj",
                    key_v = "v_proj",
                    key_o = "o_proj",
                    qmap = "block.attn",
                    out_dtype = torch.float,
                ),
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
                    out_dtype = torch.float,
                    interm_dtype = torch.float,
                ),
            )
            for idx in range(config.num_hidden_layers)
        ]

        self.last_kv_module_idx = len(self.modules) - 1

        if config.final_norm:
            self.modules.append(
                RMSNorm(
                    config = config,
                    key = "norm",
                    rms_norm_eps = config.rms_norm_eps,
                    out_dtype = torch.half,
                )
            )

        self.caps.update({
            "uncalibrated_quantize": True,
            "supports_tp": False,
            "attach_target": True,
            "mtp_draft": True,
            "default_draft_size": 2,  # best measured, Llama-3.1-8B EAGLE head
            "autosplit_load_fwd": False,
        })

        self.attached_model = None


    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        # Embedding is done by the input layer, through the target's table
        return prepare_for_attn(input_ids, params)


    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        raise NotImplementedError("EAGLE draft model does not have its own chat template")


    def attach_to(self, target):
        """
        Borrow the target's embed_tokens / lm_head. EAGLE-1 heads are trained on the trunk's post-final-norm
        state (the HF base model's last_hidden_state, also what vLLM feeds them). Llama-3.1-8B head, teacher-forced
        top-1: 0.55 on that state, 0.37 on the pre-norm residual
        """
        self.input_layer.attached_model = weakref.ref(target)
        self.attached_model = weakref.ref(target)
        assert isinstance(target.modules[0], Embedding), "Expected Embedding as first target module"
        assert isinstance(target.modules[-1], Linear), "Expected Linear lm_head as last target module"
        target_norm = target.modules[target.logit_layer_idx - 1]
        assert isinstance(target_norm, RMSNorm), "Expected target final RMSNorm immediately before lm_head"
        self.draft_verifier_params = {
            "export_state_norm_keys": {target_norm.key},
        }


    def default_load_shape_dtype(self, chunk_size):
        return (1, 1), torch.long


    def default_load_params(self, max_chunk_size):
        return {}


    def sample_from_state(
        self,
        state: torch.Tensor,
        params: dict
    ) -> torch.Tensor:
        # Without a final norm the state is the float residual stream
        return self.attached_model().lm_head_argmax(state.half(), params)
