from __future__ import annotations
from typing_extensions import override
import os
import torch

from ..model.config import Config, no_default
from ..model.model import Model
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
    ExpandStreams,
    GatedResidual,
    PLELayer,
)
from ..modules.gated_rmsnorm import GatedRMSNorm
from ..modules.qsa_indexer import QSAIndexer
from ..modules.attn import prepare_for_attn
from ..cache.recurrent_util import prepare_for_recurrence
from ..util.rope import RoPE
from .qwen3_5 import Qwen3_5VLBaseConfig, Qwen3_5VLMoeBaseConfig
from .qwen4_exp_mtp import Qwen4ExpMTPModel

# Qwen3.8-Flash-Next (qwen4_exp): Qwen3.5-MoE lineage with QSA sparse full-attention layers
# (indexer-selected 4-token blocks over standard GQA), low-rank gated-residual hyper-connections
# in place of input/post layernorms (4 fp32 streams, elementwise mixing), a sigmoid-gated GDN
# output norm, and a PLE layer injecting hashed n-gram embeddings (51.2B-row table, streamed
# from disk by default) into the stream stack ahead of one early layer. No final model norm:
# the combine-less hyper_connection_mixer collapses the streams before the head.
#
# Qwen4 as transformers registers it:
#   qwen4_moe   the same model under its release name (the transformers classes are copies of Qwen4Exp); only
#               config defaults differ
#   qwen4       the dense member: a plain SwiGLU MLP in place of the MoE and no PLE layer, everything else as
#               above
# Their checkpoints were not public when this was written. Whatever transformers does not cover (the MTP head,
# the on-disk tensor layout) is assumed to follow Qwen3.8-Flash-Next
#
# Agnes 3.1 (public checkpoints on the same Qwen4Exp / Qwen3-VL stack):
#   agnes_moe   Agnes-3.1-Flash (AgnesMoeForConditionalGeneration): same architecture as qwen4_moe
#   agnes_pro   Agnes-3.1-Pro (AgnesProForConditionalGeneration): same architecture as qwen4_exp (with YaRN RoPE)


def read_qwen4_config(config: Config, text_cfg: str | None, indexer_defaults: dict):
    """The qwen4 family's additions to a Qwen3.5 base config. indexer_defaults: the transformers config class's
    defaults for the indexer keys, which a config written by transformers leaves out"""
    pfx = lambda key: key if not text_cfg else f"{text_cfg}->{key}"

    # Gated-residual hyper-connections
    config.hc_mult = config.read_cfg(int, pfx("hc_count"), 4)

    # QSA indexer
    config.indexer_n_heads = config.read_cfg(int, pfx("indexer_n_heads"), indexer_defaults.get("n_heads", no_default))
    config.indexer_kv_heads = config.read_cfg(int, pfx("indexer_kv_heads"), 1)
    config.indexer_head_dim = config.read_cfg(int, pfx("indexer_head_dim"), indexer_defaults.get("head_dim", no_default))
    config.indexer_budget = config.read_cfg(int, pfx("indexer_budget"), indexer_defaults.get("budget", no_default))
    config.indexer_compress_ratio = config.read_cfg(int, pfx("indexer_compress_ratio"), 4)

    # GDN output gate
    config.output_gate_type = config.read_cfg(str, pfx("output_gate_type"), "silu")

    # PLE / n-gram embedding: MoE members only (transformers builds none for the dense one)
    config.ple_layer_ids = config.read_cfg(list, pfx("ple_layer_ids"), []) if config.use_moe else []   # 1-based
    if config.ple_layer_ids:
        config.ple_embed_dim = config.read_cfg(int, pfx("ple_embed_dim"), config.hidden_size)
        config.ple_conv_kernel_size = config.read_cfg(int, pfx("ple_conv_kernel_size"), 4)
        config.ngram_size = config.read_cfg(int, pfx("ngram_size"), 3)
        config.heads_per_ngram = config.read_cfg(int, pfx("heads_per_ngram"), 8)
        eos = config.read_cfg([int, list], pfx("eos_token_id"), no_default)
        config.ple_eos_token_id = eos[0] if isinstance(eos, list) else eos

    # Multimodal token ids: the family's own, where the base configs fall back on Qwen3-VL's
    if text_cfg:
        if config.image_token_id is None:
            config.image_token_id = 248056
        if config.vision:
            config.vision_start_token_id = config.read_cfg(int, "vision_start_token_id", 248053)
            config.vision_end_token_id = config.read_cfg(int, "vision_end_token_id", 248054)


def _qwen4_vision_model(directory: str, text_cfg: str | None):
    # Identical tower to Qwen3.5 (HF: the Qwen4 vision models subclass Qwen3_5MoeVisionModel with no changes;
    # no deepstack). Text-only checkpoints (converted dirs without a transplanted tower) are detected by the
    # missing preprocessor config
    from .qwen3_vl import Qwen3VLVisionModel
    has_vision = text_cfg is not None and os.path.exists(os.path.join(directory, "preprocessor_config.json"))
    return Qwen3VLVisionModel if has_vision else None


class Qwen4ExpConfig(Qwen3_5VLMoeBaseConfig):
    arch_string = "Qwen4ExpForConditionalGeneration"
    text_cfg = "text_config"
    use_moe = True
    # transformers leaves the indexer keys without defaults here
    indexer_defaults = {}

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            self.text_cfg,
            self.text_model(),
            _qwen4_vision_model(directory, self.text_cfg),
            Qwen4ExpMTPModel,
            **kwargs
        )
        read_qwen4_config(self, self.text_cfg, self.indexer_defaults)

    @classmethod
    def text_model(cls):
        return Qwen4ExpModel


class Qwen4MoeVLConfig(Qwen4ExpConfig):
    arch_string = "Qwen4MoeForConditionalGeneration"
    indexer_defaults = {"n_heads": 4, "head_dim": 256, "budget": 2048}

    @classmethod
    def text_model(cls):
        return Qwen4MoeVLModel


class Qwen4MoeConfig(Qwen4MoeVLConfig):
    arch_string = "Qwen4MoeForCausalLM"
    text_cfg = None

    @classmethod
    def text_model(cls):
        return Qwen4MoeModel


class AgnesMoeVLConfig(Qwen4MoeVLConfig):
    arch_string = "AgnesMoeForConditionalGeneration"

    @classmethod
    def text_model(cls):
        return AgnesMoeVLModel


class AgnesProVLConfig(Qwen4ExpConfig):
    arch_string = "AgnesProForConditionalGeneration"

    @classmethod
    def text_model(cls):
        return AgnesProVLModel


class Qwen4VLConfig(Qwen3_5VLBaseConfig):
    arch_string = "Qwen4ForConditionalGeneration"
    text_cfg = "text_config"
    use_moe = False
    indexer_defaults = {"n_heads": 16, "head_dim": 256, "budget": 2048}

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            self.text_cfg,
            self.text_model(),
            _qwen4_vision_model(directory, self.text_cfg),
            Qwen4ExpMTPModel,
            **kwargs
        )
        if "mtp" in self.model_classes:
            assert not self.mtp_use_dedicated_embeddings, "MTP dedicated embeddings not currently supported"
        read_qwen4_config(self, self.text_cfg, self.indexer_defaults)

    @classmethod
    def text_model(cls):
        return Qwen4VLModel


class Qwen4Config(Qwen4VLConfig):
    arch_string = "Qwen4ForCausalLM"
    text_cfg = None

    @classmethod
    def text_model(cls):
        return Qwen4Model


def build_qwen4_block(
    config: Qwen4ExpConfig | Qwen4VLConfig,
    key: str,
    layer_idx: int,
    layer_type: str,
    qbits_key: str = "bits",
) -> TransformerBlock:
    """One qwen4 decoder block (shared by the trunk and the MTP head): gated-residual hyper-connection sites,
    GDN (sigmoid-gated norm) or QSA full attention, MoE + shared expert or a dense MLP."""
    # Extra bits for the mixers of a MoE member, where the experts hold nearly all of the weights
    hq_bits = 2 if config.use_moe else 0

    def _hc(site: str):
        return GatedResidual(
            config = config,
            key = f"{key}.{site}",
            hc_mult = config.hc_mult,
            hidden_size = config.hidden_size,
            rms_norm_eps = config.rms_norm_eps,
        )

    return TransformerBlock(
        config = config,
        key = key,
        layer_idx = layer_idx,
        qbits_key = qbits_key,
        attn_hc = _hc("attn_hyper_connection"),
        mlp_hc = _hc("mlp_hyper_connection"),
        attn = (
            GatedDeltaNet(
                config = config,
                key = f"{key}.linear_attn",
                layer_idx = layer_idx,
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
                norm = GatedRMSNorm(
                    config, f"{key}.linear_attn.norm",
                    config.rms_norm_eps, out_dtype = torch.half,
                    gate_activation = config.output_gate_type,
                ),
                qmap = "block.attn",
                out_dtype = torch.float,
                select_hq_bits = hq_bits,
            )
            if layer_type == "linear_attention" else
            Attention(
                config = config,
                key = f"{key}.self_attn",
                layer_idx = layer_idx,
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
                qbits_key = qbits_key,
                q_norm = RMSNorm(
                    config = config,
                    key = f"{key}.self_attn.q_norm",
                    rms_norm_eps = config.rms_norm_eps,
                    constant_bias = 1.0,
                ),
                k_norm = RMSNorm(
                    config = config,
                    key = f"{key}.self_attn.k_norm",
                    rms_norm_eps = config.rms_norm_eps,
                    constant_bias = 1.0,
                ),
                out_dtype = torch.float,
                interleaved_gate = True,
                select_hq_bits = hq_bits,
                qsa_indexer = QSAIndexer(
                    config = config,
                    key = f"{key}.self_attn.indexer",
                    hidden_size = config.hidden_size,
                    n_heads = config.indexer_n_heads,
                    kv_heads = config.indexer_kv_heads,
                    head_dim = config.indexer_head_dim,
                    token_budget = config.indexer_budget,
                    compress_ratio = config.indexer_compress_ratio,
                    rms_norm_eps = config.rms_norm_eps,
                    qmap = "block.attn",
                    qbits_key = qbits_key,
                ),
            )
        ),
        mlp = BlockSparseMLP(
            config = config,
            key = f"{key}.mlp",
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
            # 512 experts: the margin between the 10th and 11th logit is routinely below fp16
            # resolution, so the selection runs on the fp32 projection
            router_dtype = torch.float,
            transpose_fused_weights = False,
            qmap = "block.mlp",
            qbits_key = qbits_key,
            interm_dtype = torch.half,
            out_dtype = torch.float,
            shared_experts = GatedMLP(
                config = config,
                key = f"{key}.mlp.shared_expert",
                hidden_size = config.hidden_size,
                intermediate_size = config.shared_expert_intermediate_size,
                key_up = "up_proj",
                key_gate = "gate_proj",
                key_down = "down_proj",
                qmap = "block.mlp",
                qbits_key = qbits_key,
                interm_dtype = torch.half,
                out_dtype = torch.float,
                select_hq_bits = 2,
            )
        ) if config.use_moe else
        GatedMLP(
            config = config,
            key = f"{key}.mlp",
            hidden_size = config.hidden_size,
            intermediate_size = config.intermediate_size,
            key_up = "up_proj",
            key_gate = "gate_proj",
            key_down = "down_proj",
            qmap = "block.mlp",
            qbits_key = qbits_key,
            interm_dtype = torch.half,
            out_dtype = torch.float,
        ),
    )


class Qwen4ExpModel(Model):
    config_class = Qwen4ExpConfig

    def __init__(
        self,
        config: Qwen4ExpConfig | Qwen4VLConfig,
        **kwargs
    ):
        super().__init__(config, **kwargs)
        key_prefix = "model.language_model"

        self.modules += [
            Embedding(
                config = config,
                key = f"{key_prefix}.embed_tokens",
                vocab_size = config.vocab_size,
                hidden_size = config.hidden_size,
            ),
            ExpandStreams(
                config = config,
                key = "hc_expand",
                hc_mult = config.hc_mult,
            ),
        ]

        self.first_block_idx = len(self.modules)

        for idx in range(config.num_hidden_layers):
            if (idx + 1) in config.ple_layer_ids:
                self.modules += [
                    PLELayer(
                        config = config,
                        key = f"{key_prefix}.layers.{idx}.ple",
                        layer_idx = -(idx + 1),
                        hidden_size = config.hidden_size,
                        hc_mult = config.hc_mult,
                        ple_embed_dim = config.ple_embed_dim,
                        ngram_size = config.ngram_size,
                        heads_per_ngram = config.heads_per_ngram,
                        eos_token_id = config.ple_eos_token_id,
                        conv_kernel_size = config.ple_conv_kernel_size,
                        rms_norm_eps = config.rms_norm_eps,
                        # PLE hashing must see the literal MM placeholder token where the generator
                        # substitutes embedding alias ids (HF hashes the placeholder like any other token)
                        mm_token_id = config.image_token_id,
                    )
                ]

            self.modules += [
                build_qwen4_block(
                    config,
                    f"{key_prefix}.layers.{idx}",
                    idx,
                    config.layer_types[idx],
                )
            ]

        self.last_kv_module_idx = len(self.modules) - 1

        # No final model norm: the combine-less mixer collapses the stream stack
        self.modules += [
            GatedResidual(
                config = config,
                key = f"{key_prefix}.hyper_connection_mixer",
                hc_mult = config.hc_mult,
                hidden_size = config.hidden_size,
                rms_norm_eps = config.rms_norm_eps,
                use_combine = False,
                out_dtype = torch.half,
            ),
            Linear(
                config = config,
                key = "lm_head",
                qbits_key = "head_bits",
                in_features = config.hidden_size,
                out_features = config.vocab_size,
                qmap = "block",
                caps = {"logits_output": True}
            )
        ]

        self.logit_layer_idx = len(self.modules) - 1
        GatedResidual.link_sites(self.modules)

        if config.use_moe:
            self.calibration_all_experts = True
        self.caps.update({
            # QSA attention layers run whole on one device; PLE layers are replicated per rank
            "supports_tp": True,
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
            p += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        p += f"<|im_start|>user\n{prompt}<|im_end|>\n"
        p += f"<|im_start|>assistant\n"
        return p


class Qwen4MoeVLModel(Qwen4ExpModel):
    config_class = Qwen4MoeVLConfig


class Qwen4MoeModel(Qwen4ExpModel):
    config_class = Qwen4MoeConfig


class Qwen4VLModel(Qwen4ExpModel):
    config_class = Qwen4VLConfig


class Qwen4Model(Qwen4ExpModel):
    config_class = Qwen4Config


class AgnesMoeVLModel(Qwen4ExpModel):
    config_class = AgnesMoeVLConfig


class AgnesProVLModel(Qwen4ExpModel):
    config_class = AgnesProVLConfig
