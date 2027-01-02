from __future__ import annotations
from typing_extensions import override
import torch
import os
import json

from ..model.config import Config, no_default
from ..model.model import Model
from ..util.rope import RopeStyle, RoPE
from ..modules import (
    RMSNorm,
    Embedding,
    TransformerBlock,
    Attention,
    BlockSparseMLP,
    Linear,
    GatedDeltaNet,
    GatedMLP,
    GDNState,
)
from ..modules.arch_specific.qwen3_vl import DeepstackEmbed
from ..modules.attn import prepare_for_attn
from ..cache.recurrent_util import prepare_for_recurrence
from .qwen3_vl import read_qwen3_vl_vision_config, read_qwen3_vl_pp_config, Qwen3VLVisionModel
from .qwen3_5_mtp import Qwen3_5MTPModel, Qwen3_5MoeMTPModel


_LAYER_TYPE_ALIASES = {
    # "indexed_attention": what transformers renames the QSA full-attention layers of the qwen4 family to, and
    # writes back when it saves a config
    "indexed_attention": "full_attention",
    # Agnes 3.1 checkpoints name the same GDN and QSA layers after their mechanisms
    "agnes_delta_attention": "linear_attention",
    "agnes_global_attention": "full_attention",
}


def read_qwen3_5_layer_types(config: Config, text_config_path: str, num_layers: int, full_attention_interval: int) -> list[str]:
    key = f"{text_config_path}->layer_types" if text_config_path else "layer_types"
    layer_types = config.read_cfg(list, key, None)
    if layer_types is not None:
        assert len(layer_types) == num_layers, \
            "Length of text_config->layer_types key doesn't match number of hidden layers"
        layer_types = [_LAYER_TYPE_ALIASES.get(t, t) for t in layer_types]
        for t in layer_types:
            if t not in ["linear_attention", "full_attention"]:
                raise ValueError(f"Unknown layer type in text_config->layer_types: {t}")
        return layer_types

    return [
        "full_attention" if (idx + 1) % full_attention_interval == 0 else "linear_attention"
        for idx in range(num_layers)
    ]


class Qwen3_5VLBaseConfig(Config):

    def __init__(
        self,
        directory: str,
        text_cfg: str | None = "text_config",
        text_model = None,
        vision_model = None,
        mtp_model = None,
        **kwargs,
    ):
        super().__init__(
            directory,
            ({"text": text_model} if text_model else {}) |
            ({"vision": vision_model} if vision_model else {}) |
            ({"mtp": mtp_model} if mtp_model else {}),
            **kwargs
        )

        def pfx(key):
            nonlocal text_cfg
            return key if not text_cfg else f"{text_cfg}->{key}"

        # Attention params
        self.head_dim = self.read_cfg(int, pfx("head_dim"), None)
        self.hidden_size = self.read_cfg(int, pfx("hidden_size"), no_default)
        self.num_q_heads = self.read_cfg(int, pfx("num_attention_heads"), no_default)
        self.num_kv_heads = self.read_cfg(int, pfx("num_key_value_heads"), self.num_q_heads)
        self.full_attention_interval = self.read_cfg(int, pfx("full_attention_interval"), 4)

        if not self.head_dim:
            self.head_dim = self.hidden_size // self.num_q_heads

        # Linear attn params
        self.linear_conv_kernel_dim = self.read_cfg(int, pfx("linear_conv_kernel_dim"), 4)
        self.linear_num_key_heads = self.read_cfg(int, pfx("linear_num_key_heads"), 16)
        self.linear_num_value_heads = self.read_cfg(int, pfx("linear_num_value_heads"), 32)
        self.linear_key_head_dim = self.read_cfg(int, pfx("linear_key_head_dim"), 128)
        self.linear_value_head_dim = self.read_cfg(int, pfx("linear_value_head_dim"), 128)

        # MLP params
        self.assert_cfg(str, pfx("hidden_act"), "silu", True)
        self.intermediate_size = self.read_cfg(int, pfx("intermediate_size"), no_default)

        # Norms
        self.rms_norm_eps = self.read_cfg(float, pfx("rms_norm_eps"), no_default)

        # Layers
        self.num_hidden_layers = self.read_cfg(int, pfx("num_hidden_layers"), no_default)
        self.tie_word_embeddings = self.read_cfg(bool, "tie_word_embeddings", False)
        self.layer_types = read_qwen3_5_layer_types(
            self,
            text_cfg,
            self.num_hidden_layers,
            self.full_attention_interval,
        )

        # RoPE
        self.rope_settings = self.read_rope_settings_default(
            RopeStyle.NEOX,
            default_rope_theta = 10000000,
            config_dict = self.read_cfg(dict, text_cfg, no_default) if text_cfg else None
        )

        # Vision model settings
        if vision_model:
            read_vision_config = self.read_cfg(dict, "vision_config", no_default)
            self.vision = read_qwen3_vl_vision_config(read_vision_config)

            prep_path = os.path.join(self.directory, "preprocessor_config.json")
            with open(prep_path, encoding = "utf8") as f:
                read_prep_config = json.load(f)
            self.vision_pp = read_qwen3_vl_pp_config(read_prep_config)

            self.vision_start_token_id = self.read_cfg(int, "vision_start_token_id", 151652)
            self.vision_end_token_id = self.read_cfg(int, "vision_end_token_id", 151653)
        else:
            self.vision = None
            self.vision_pp = None

        # MTP (multi-token prediction) head — informational; head loaded as separate draft model
        # Drop the component when the checkpoint carries no mtp.* tensors (e.g. Agnes-3.1-Pro)
        self.mtp_num_hidden_layers = self.read_cfg(int, pfx("mtp_num_hidden_layers"), 0)
        self.mtp_use_dedicated_embeddings = self.read_cfg(bool, pfx("mtp_use_dedicated_embeddings"), False)
        if self.mtp_num_hidden_layers == 0 or not self.stc.has_tensor("mtp.pre_fc_norm_hidden.weight"):
            self.model_classes.pop("mtp", None)   # only registered by the configs that pass an mtp_model


class Qwen3_5VLConfig(Qwen3_5VLBaseConfig):
    arch_string = "Qwen3_5ForConditionalGeneration"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            "text_config",
            Qwen3_5VLModel,
            Qwen3VLVisionModel,
            Qwen3_5MTPModel,
            **kwargs
        )


class Qwen3_5Config(Qwen3_5VLBaseConfig):
    arch_string = "Qwen3_5ForCausalLM"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            None,
            Qwen3_5Model,
            None,
            **kwargs
        )


class Qwen3_5VLMoeBaseConfig(Config):

    def __init__(
        self,
        directory: str,
        text_cfg: str | None = "text_config",
        text_model = None,
        vision_model = None,
        mtp_model = None,
        **kwargs,
    ):
        super().__init__(
            directory,
            ({"text": text_model} if text_model else {}) |
            ({"vision": vision_model} if vision_model else {}) |
            ({"mtp": mtp_model} if mtp_model else {}),
            **kwargs
        )

        def pfx(key):
            nonlocal text_cfg
            return key if not text_cfg else f"{text_cfg}->{key}"

        # Attention params
        self.head_dim = self.read_cfg(int, pfx("head_dim"), None)
        self.hidden_size = self.read_cfg(int, pfx("hidden_size"), no_default)
        self.num_q_heads = self.read_cfg(int, pfx("num_attention_heads"), no_default)
        self.num_kv_heads = self.read_cfg(int, pfx("num_key_value_heads"), self.num_q_heads)
        self.full_attention_interval = self.read_cfg(int, pfx("full_attention_interval"), 4)

        if not self.head_dim:
            self.head_dim = self.hidden_size // self.num_q_heads

        # Linear attn params
        self.linear_conv_kernel_dim = self.read_cfg(int, pfx("linear_conv_kernel_dim"), 4)
        self.linear_num_key_heads = self.read_cfg(int, pfx("linear_num_key_heads"), 16)
        self.linear_num_value_heads = self.read_cfg(int, pfx("linear_num_value_heads"), 32)
        self.linear_key_head_dim = self.read_cfg(int, pfx("linear_key_head_dim"), 128)
        self.linear_value_head_dim = self.read_cfg(int, pfx("linear_value_head_dim"), 128)

        # MLP params
        self.assert_cfg(str, pfx("hidden_act"), "silu", True)
        self.assert_cfg(bool, pfx("norm_topk_prob"), True, True)
        self.moe_intermediate_size = self.read_cfg(int, pfx("moe_intermediate_size"), no_default)
        self.num_experts = self.read_cfg(int, pfx("num_experts"), no_default)
        self.num_experts_per_tok = self.read_cfg(int, pfx("num_experts_per_tok"), no_default)
        self.shared_expert_intermediate_size = self.read_cfg(int, pfx("shared_expert_intermediate_size"), 512)

        # Norms
        self.rms_norm_eps = self.read_cfg(float, pfx("rms_norm_eps"), no_default)

        # Layers
        self.num_hidden_layers = self.read_cfg(int, pfx("num_hidden_layers"), no_default)
        self.tie_word_embeddings = self.read_cfg(bool, "tie_word_embeddings", False)
        self.layer_types = read_qwen3_5_layer_types(
            self,
            text_cfg,
            self.num_hidden_layers,
            self.full_attention_interval,
        )

        # RoPE
        self.rope_settings = self.read_rope_settings_default(
            RopeStyle.NEOX,
            default_rope_theta = 10000000,
            config_dict = self.read_cfg(dict, text_cfg, no_default) if text_cfg else None
        )

        # Vision model settings
        if vision_model:
            read_vision_config = self.read_cfg(dict, "vision_config", no_default)
            self.vision = read_qwen3_vl_vision_config(read_vision_config)

            prep_path = os.path.join(self.directory, "preprocessor_config.json")
            with open(prep_path, encoding = "utf8") as f:
                read_prep_config = json.load(f)
            self.vision_pp = read_qwen3_vl_pp_config(read_prep_config)

            self.vision_start_token_id = self.read_cfg(int, "vision_start_token_id", 151652)
            self.vision_end_token_id = self.read_cfg(int, "vision_end_token_id", 151653)
        else:
            self.vision = None
            self.vision_pp = None

        # MTP (multi-token prediction) head — informational; head loaded as separate draft model
        # Drop the component when the checkpoint carries no mtp.* tensors (e.g. Agnes-3.1-Pro)
        self.mtp_num_hidden_layers = self.read_cfg(int, pfx("mtp_num_hidden_layers"), 0)
        self.mtp_use_dedicated_embeddings = self.read_cfg(bool, pfx("mtp_use_dedicated_embeddings"), False)
        if self.mtp_num_hidden_layers == 0 or not self.stc.has_tensor("mtp.pre_fc_norm_hidden.weight"):
            self.model_classes.pop("mtp", None)   # only registered by the configs that pass an mtp_model
        else:
            assert not self.mtp_use_dedicated_embeddings, "MTP dedicated embeddings not currently supported"


class Qwen3_5VLMoeConfig(Qwen3_5VLMoeBaseConfig):
    arch_string = "Qwen3_5MoeForConditionalGeneration"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            "text_config",
            Qwen3_5VLMoeModel,
            Qwen3VLVisionModel,
            Qwen3_5MoeMTPModel,
            **kwargs
        )


class Qwen3_5MoeConfig(Qwen3_5VLMoeBaseConfig):
    arch_string = "Qwen3_5MoeForCausalLM"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            None,
            Qwen3_5MoeModel,
            None,
            **kwargs
        )


class Qwen3_5BaseModel(Model):

    def __init__(
        self,
        config: Qwen3_5VLBaseConfig | Qwen3_5VLMoeBaseConfig,
        key_prefix: str,
        use_moe: bool,
        **kwargs
    ):
        super().__init__(config, **kwargs)
        self.use_moe = use_moe

        self.modules += [
            Embedding(
                config = config,
                key = f"{key_prefix}.embed_tokens",
                vocab_size = config.vocab_size,
                hidden_size = config.hidden_size,
            )
        ]

        self.first_block_idx = len(self.modules)

        for idx in range(config.num_hidden_layers):
            self.modules += [
                TransformerBlock(
                    config = config,
                    key = f"{key_prefix}.layers.{idx}",
                    layer_idx = idx,
                    attn_norm = RMSNorm(
                        config = config,
                        key = f"{key_prefix}.layers.{idx}.input_layernorm",
                        rms_norm_eps = config.rms_norm_eps,
                        constant_bias = 1.0,
                    ),
                    attn = (
                        GatedDeltaNet(
                            config = config,
                            key = f"{key_prefix}.layers.{idx}.linear_attn",
                            layer_idx = idx,
                            hidden_size = config.hidden_size,
                            k_head_dim = config.linear_key_head_dim,
                            v_head_dim = config.linear_value_head_dim,
                            num_k_heads = config.linear_num_key_heads,
                            num_v_heads = config.linear_num_value_heads,
                            rms_norm_eps = config.rms_norm_eps,
                            conv_kernel_size = config.linear_conv_kernel_dim,
                            key_a_log = "A_log",
                            key_dt_bias = "dt_bias",
                            key_conv1d = "conv1d",
                            key_qkv = "in_proj_qkv",
                            key_z = "in_proj_z",
                            key_b = "in_proj_b",
                            key_a = "in_proj_a",
                            key_norm = "norm",
                            key_o = "out_proj",
                            qmap = "block.attn",
                            out_dtype = torch.float,
                            select_hq_bits = 2 if use_moe else 0,
                        )
                        if config.layer_types[idx] == "linear_attention" else
                        Attention(
                            config = config,
                            key = f"{key_prefix}.layers.{idx}.self_attn",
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
                            q_norm = RMSNorm(
                                config = config,
                                key = f"{key_prefix}.layers.{idx}.self_attn.q_norm",
                                rms_norm_eps = config.rms_norm_eps,
                                constant_bias = 1.0,
                            ),
                            k_norm = RMSNorm(
                                config = config,
                                key = f"{key_prefix}.layers.{idx}.self_attn.k_norm",
                                rms_norm_eps = config.rms_norm_eps,
                                constant_bias = 1.0,
                            ),
                            out_dtype = torch.float,
                            interleaved_gate = True,
                            select_hq_bits = 2 if use_moe else 0,
                        )
                    ),
                    mlp_norm = RMSNorm(
                        config = config,
                        key = f"{key_prefix}.layers.{idx}.post_attention_layernorm",
                        rms_norm_eps = config.rms_norm_eps,
                        constant_bias = 1.0,
                    ),
                    mlp = (
                        BlockSparseMLP(
                            config = config,
                            key = f"{key_prefix}.layers.{idx}.mlp",
                            hidden_size = config.hidden_size,
                            intermediate_size = config.moe_intermediate_size,
                            num_experts = config.num_experts,
                            num_experts_per_tok = config.num_experts_per_tok,
                            key_up = "experts.{expert_idx}.up_proj",
                            key_gate = "experts.{expert_idx}.gate_proj",
                            key_down = "experts.{expert_idx}.down_proj",
                            key_gate_up_split = "experts.gate_up_proj",
                            key_down_split = "experts.down_proj",
                            key_routing_gate = "gate",
                            key_shared_gate = "shared_expert_gate",
                            transpose_fused_weights = False,
                            qmap = "block.mlp",
                            interm_dtype = torch.half,
                            out_dtype = torch.float,
                            shared_experts = GatedMLP(
                                config = config,
                                key = f"{key_prefix}.layers.{idx}.mlp.shared_expert",
                                hidden_size = config.hidden_size,
                                intermediate_size = config.shared_expert_intermediate_size,
                                key_up = "up_proj",
                                key_gate = "gate_proj",
                                key_down = "down_proj",
                                qmap = "block.mlp",
                                interm_dtype = torch.half,
                                out_dtype = torch.float,
                                select_hq_bits = 2,
                            )
                        ) if use_moe else
                        GatedMLP(
                            config = config,
                            key = f"{key_prefix}.layers.{idx}.mlp",
                            hidden_size = config.hidden_size,
                            intermediate_size = config.intermediate_size,
                            key_up = "up_proj",
                            key_gate = "gate_proj",
                            key_down = "down_proj",
                            qmap = "block.mlp",
                            interm_dtype = torch.half,
                            out_dtype = torch.float,
                        )
                    ),
                )
            ]

            if config.vision and config.vision.deepstack_visual_indexes:
                if idx < len(config.vision.deepstack_visual_indexes):
                    self.modules += [
                        DeepstackEmbed(
                            config = config,
                            key = f"{key_prefix}.layers.{idx}.deepstack_embed",
                            deepstack_index = idx,
                        )
                    ]

        self.last_kv_module_idx = len(self.modules) - 1

        head_alt_key = None
        if config.tie_word_embeddings and not self.config.stc.has_tensor("lm_head"):
            head_alt_key = f"{key_prefix}.embed_tokens"

        self.modules += [
            RMSNorm(
                config = config,
                key = f"{key_prefix}.norm",
                rms_norm_eps = config.rms_norm_eps,
                out_dtype = torch.half,
                constant_bias = 1.0,
            ),
            Linear(
                config = config,
                key = "lm_head",
                qbits_key = "head_bits",
                alt_key = head_alt_key,
                in_features = config.hidden_size,
                out_features = config.vocab_size,
                qmap = "block",
                caps = {"logits_output": True}
            )
        ]

        self.logit_layer_idx = len(self.modules) - 1

        if use_moe:
            self.calibration_all_experts = True

        # Mark that we need recurrent cache for generation
        self.caps.update({
            "recurrent_states": True,
            "default_recurrent_checkpoint_interval": 2048,
            "linear_attn": True,
        })
        self.recurrent_state_cls = GDNState

        # Generator needs MRoPE freqs when using MMEmbeddings
        if config.vision:
            self.caps.update({"mrope": True})
            self.g_rope = RoPE("cpu", config.rope_settings)

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        input_ids = prepare_for_attn(input_ids, params)
        prepare_for_recurrence(input_ids, params, self)
        return input_ids

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        p = ""
        if system_prompt:
            p += f"<|im_start|>system\n"
            p += f"{system_prompt}<|im_end|>\n"
        p += f"<|im_start|>user\n"
        p += f"{prompt}<|im_end|>\n"
        p += f"<|im_start|>assistant\n"
        return p


class Qwen3_5VLModel(Qwen3_5BaseModel):
    config_class = Qwen3_5VLConfig

    def __init__(
        self,
        config: Qwen3_5VLConfig,
        **kwargs
    ):
        super().__init__(
            config = config,
            key_prefix = "model.language_model",
            use_moe = False,
            **kwargs,
        )


class Qwen3_5Model(Qwen3_5BaseModel):
    config_class = Qwen3_5Config

    def __init__(
        self,
        config: Qwen3_5Config,
        **kwargs
    ):
        super().__init__(
            config = config,
            key_prefix = "model.language_model",
            use_moe = False,
            **kwargs,
        )


class Qwen3_5VLMoeModel(Qwen3_5BaseModel):
    config_class = Qwen3_5VLMoeConfig

    def __init__(
        self,
        config: Qwen3_5VLMoeConfig,
        **kwargs
    ):
        super().__init__(
            config = config,
            key_prefix = "model.language_model",
            use_moe = True,
            **kwargs,
        )


class Qwen3_5MoeModel(Qwen3_5BaseModel):
    config_class = Qwen3_5MoeConfig

    def __init__(
        self,
        config: Qwen3_5MoeConfig,
        **kwargs
    ):
        super().__init__(
            config = config,
            key_prefix = "model.language_model",
            use_moe = True,
            **kwargs,
        )
