from __future__ import annotations
from typing_extensions import override
from types import SimpleNamespace
import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..model.config import Config, no_default
from ..model.model import Model
from ..util.rope import RopeSettings, RopeStyle
from ..util.file import read_dict
from ..util.tensor import to2
from .mm_processing.common import convert_to_rgb, normalize_image, size_to_longest_edge_and_patch_size
from ..modules import (
    RMSNorm,
    Embedding,
    TransformerBlock,
    Attention,
    GatedDeltaNet,
    GDNState,
    GatedMLP,
    BlockSparseMLP,
    Linear,
    Conv,
    MLP,
    ExpandStreams,
    WideResidual,
)
from ..modules.attn import prepare_for_attn
from ..modules.nemosand import NemoSandPreBlock
from ..modules.qsa_indexer import DSAIndexer
from ..modules.arch_specific.mistral3 import Mistral3PatchMerger
from ..cache.recurrent_util import prepare_for_recurrence
from ..tokenizer import Tokenizer, MMEmbedding
from ..util.nemosand_manifest import NemoSandManifest
from .nemochonk_mtp import NemoChonkMTPModel


def parse_hybrid_layer_pattern(pattern: str) -> list[dict]:
    """Parse Mistral 5 / NemoChonk hybrid_layer_pattern into decoder block specs.

    Characters:
      - 'M': Gated DeltaProduct (GDP) linear attention mixer
      - '*': NoPE Sparse MQA + DSA Lightning Indexer mixer
      - '-': Dense Clamped ReLU^2 FFN (attaches to preceding mixer)
      - 'E': Latent Shortcut MoE FFN (attaches to preceding mixer)
    """
    blocks: list[dict] = []
    for sublayer_idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            blocks.append({
                "block_idx": len(blocks),
                "mixer_type": "gdp" if ch == "M" else "sparse_mqa",
                "mixer_sublayer_idx": sublayer_idx,
                "ffn_type": "none",
                "ffn_sublayer_idx": None,
            })
        elif ch in ("-", "E"):
            if not blocks:
                raise ValueError(f"FFN {ch!r} at sublayer {sublayer_idx} has no preceding mixer")
            if blocks[-1]["ffn_type"] != "none":
                raise ValueError(f"Back-to-back FFNs at sublayer {sublayer_idx} in pattern {pattern!r}")
            blocks[-1]["ffn_type"] = "dense" if ch == "-" else "moe"
            blocks[-1]["ffn_sublayer_idx"] = sublayer_idx
        else:
            raise ValueError(f"Unknown character {ch!r} in hybrid_layer_pattern {pattern!r}")
    return blocks


def nemochonk_block(
    config: NemoChonkConfig,
    key: str,
    layer_idx: int,
    mixer_type: str,
    ffn_type: str,
    single_stream: bool = False,
    qbits_key: str = "bits",
) -> TransformerBlock:
    """Build one NemoChonk decoder block statically as a standard TransformerBlock.

    Shared by the 3-stream Wide Residual trunk (single_stream=False) and the single-stream
    MTP draft head (single_stream=True).
    """
    attn_norm = RMSNorm(
        config = config,
        key = f"{key}.attention_norm",
        rms_norm_eps = config.rms_norm_eps,
    )
    attn_hc = None if single_stream else WideResidual(
        config = config,
        key = f"{key}.attention_connection",
        hc_mult = config.wide_residual_num_streams,
        max_forget = config.wide_residual_max_forget,
    )

    if mixer_type == "gdp":
        attn = GatedDeltaNet(
            config = config,
            key = f"{key}.mixer",
            layer_idx = layer_idx,
            hidden_size = config.hidden_size,
            k_head_dim = config.gdp_qk_head_dim,
            v_head_dim = config.gdp_v_head_dim,
            num_k_heads = config.gdp_n_qk_heads,
            num_v_heads = config.gdp_n_v_heads,
            rms_norm_eps = config.rms_norm_eps,
            conv_kernel_size = config.gdp_conv_kernel_size,
            num_householder = config.gdp_num_householder,
            gate_lower_bound = config.gdp_decay_lower_bound,
            key_a_log = "A_log",
            key_dt_bias = "dt_bias",
            key_conv1d = "conv1d",
            key_conv1d_q = "q_conv1d",
            key_conv1d_k = "k_conv1d",
            key_conv1d_v = "v_conv1d",
            key_q = "q_proj",
            key_k = "k_proj",
            key_v = "v_proj",
            key_z = "o_gate_proj",
            key_b = "beta_proj",
            key_a = "decay_proj",
            key_norm = "o_norm",
            norm_gate_first = True,
            norm_groups = config.gdp_n_v_heads,
            key_o = "o_proj",
            qmap = "block.attn",
            out_dtype = torch.float,
            select_hq_bits = 2,
            qbits_key = qbits_key,
        )
    elif mixer_type == "sparse_mqa":
        dsa_topk = config.mtp_dsa_topk if single_stream else config.dsa_topk
        dsa_n_heads = config.mtp_dsa_n_heads if single_stream else config.dsa_n_heads
        dsa_head_dim = config.mtp_dsa_head_dim if single_stream else config.dsa_head_dim
        dsa_norm_eps = config.mtp_dsa_norm_eps if single_stream else config.dsa_norm_eps
        attn = Attention(
            config = config,
            key = f"{key}.mixer",
            layer_idx = layer_idx,
            hidden_size = config.hidden_size,
            head_dim = config.head_dim,
            num_q_heads = config.num_q_heads,
            num_kv_heads = config.num_kv_heads,
            rope_settings = None,
            sm_scale = None,
            key_q = "q_proj",
            key_k = "k_proj",
            key_v = "v_proj",
            key_o = "o_proj",
            qmap = "block.attn",
            out_dtype = torch.float,
            select_hq_bits = 2,
            qbits_key = qbits_key,
            qsa_indexer = DSAIndexer(
                config = config,
                key = f"{key}.mixer",
                hidden_size = config.hidden_size,
                n_heads = dsa_n_heads,
                head_dim = dsa_head_dim,
                token_budget = dsa_topk,
                norm_eps = dsa_norm_eps,
            ),
        )
    else:
        raise ValueError(f"Unknown NemoChonk mixer_type: {mixer_type!r}")

    alt_mlp_hc = None
    alt_mlp_norm = None
    if ffn_type == "dense":
        mlp_norm = RMSNorm(
            config = config,
            key = f"{key}.ffn_norm",
            rms_norm_eps = config.rms_norm_eps,
        )
        mlp_hc = None if single_stream else WideResidual(
            config = config,
            key = f"{key}.ffn_connection",
            hc_mult = config.wide_residual_num_streams,
            max_forget = config.wide_residual_max_forget,
        )
        mlp = MLP(
            config = config,
            key = f"{key}.ffn",
            hidden_size = config.hidden_size,
            intermediate_size = config.intermediate_size,
            key_up = "w1",
            key_down = "w2",
            activation_fn = "clamped_relu2",
            act_limit = config.squared_relu_tanh_clamp_scale,
            qmap = "block.mlp",
            out_dtype = torch.float,
            select_hq_bits = 1,
            qbits_key = qbits_key,
        )
    elif ffn_type == "moe":
        # Shared expert reads post-attention state through ffn_connection.reader + ffn_norm;
        # routed experts read pre-attention state through shortcut_moe_reader + shortcut_moe_pre_norm
        # via BlockSparseMLP(alt_residual_channel=True).
        mlp_norm = RMSNorm(
            config = config,
            key = f"{key}.ffn_norm",
            rms_norm_eps = config.rms_norm_eps,
        )
        mlp_hc = None if single_stream else WideResidual(
            config = config,
            key = f"{key}.ffn_connection",
            hc_mult = config.wide_residual_num_streams,
            max_forget = config.wide_residual_max_forget,
        )
        use_shortcut = config.mtp_shortcut_moe if single_stream else True
        if use_shortcut:
            alt_mlp_hc = None if single_stream else WideResidual(
                config = config,
                key = f"{key}.ffn.shortcut_moe_reader",
                hc_mult = config.wide_residual_num_streams,
                use_write = False,
            )
            alt_mlp_norm = RMSNorm(
                config = config,
                key = f"{key}.ffn.shortcut_moe_pre_norm",
                rms_norm_eps = config.rms_norm_eps,
            )
        shared_mlp = None
        if config.moe_num_shared_experts > 0:
            shared_mlp = MLP(
                config = config,
                key = f"{key}.ffn",
                hidden_size = config.hidden_size,
                intermediate_size = config.moe_expert_hidden_dim * config.moe_num_shared_experts,
                key_up = "shared_w1",
                key_down = "shared_w2",
                activation_fn = "clamped_relu2",
                act_limit = config.squared_relu_tanh_clamp_scale,
                qmap = "block.mlp",
                out_dtype = torch.float,
                select_hq_bits = 1,
                qbits_key = qbits_key,
            )
        latent_norm = (
            RMSNorm(
                config = config,
                key = f"{key}.ffn.routed_expert_norm",
                rms_norm_eps = config.rms_norm_eps,
                out_dtype = torch.half,
            )
            if config.moe_expert_latent_rms_norm else None
        )
        mlp = BlockSparseMLP(
            config = config,
            key = f"{key}.ffn",
            hidden_size = config.hidden_size,
            intermediate_size = config.moe_expert_hidden_dim,
            num_experts = config.moe_num_experts,
            num_experts_per_tok = config.moe_num_experts_per_tok,
            latent_size = config.moe_expert_latent_dim,
            key_latent_in = "routed_expert_down_proj",
            key_latent_out = "routed_expert_up_proj",
            routed_latent_norm = latent_norm,
            latent_hq_bits = 2,
            key_up_split = "experts_w1_weight",
            key_down_split = "experts_w2_weight",
            key_up = "experts.{expert_idx}.w1",
            key_down = "experts.{expert_idx}.w2",
            key_routing_gate = "gate",
            key_e_score_bias = "router_biases",
            activation_fn = "clamped_relu2",
            act_limit = config.squared_relu_tanh_clamp_scale,
            router_type = "ds3",
            routed_scaling_factor = config.moe_routed_scale,
            n_group = 1,
            topk_group = 1,
            qmap = "block.moe" if use_shortcut else "block.mlp",
            interm_dtype = torch.half,
            out_dtype = torch.float,
            qbits_key = qbits_key,
            shared_experts = shared_mlp,
            alt_residual_channel = use_shortcut,
            transpose_fused_weights = False,
            ftranspose_after_load = True,
        )
    elif ffn_type == "none":
        mlp_norm = None
        mlp_hc = None
        mlp = None
    else:
        raise ValueError(f"Unknown NemoChonk ffn_type: {ffn_type!r}")

    return TransformerBlock(
        config = config,
        key = key,
        layer_idx = layer_idx,
        attn_norm = attn_norm,
        attn = attn,
        mlp_norm = mlp_norm,
        mlp = mlp,
        attn_hc = attn_hc,
        mlp_hc = mlp_hc,
        alt_mlp_hc = alt_mlp_hc,
        alt_mlp_norm = alt_mlp_norm,
        qbits_key = qbits_key,
    )


class NemoChonkConfig(Config):
    arch_string = "NemoChonkForConditionalGeneration"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        # Peek config to see whether MTP layers are present
        with open(os.path.join(directory, "config.json"), encoding = "utf8") as f:
            raw_cfg = json.load(f)
        raw_tc = raw_cfg.get("text_config", {})
        has_mtp = int(raw_tc.get("mtp_num_hidden_layers", 0) or 0) > 0
        has_vision = "vision_config" in raw_cfg and raw_cfg["vision_config"] is not None

        components = {"text": NemoChonkModel}
        if has_vision:
            components["vision"] = NemoChonkVisionModel
        if has_mtp:
            components["mtp"] = NemoChonkMTPModel

        super().__init__(directory, components, **kwargs)

        # Text trunk params
        self.hidden_size = self.read_cfg(int, "text_config->hidden_size", no_default)
        self.intermediate_size = self.read_cfg(int, "text_config->intermediate_size", no_default)
        self.num_q_heads = self.read_cfg(int, "text_config->num_attention_heads", no_default)
        self.num_kv_heads = self.read_cfg(int, "text_config->num_key_value_heads", 1)
        self.head_dim = self.read_cfg(int, "text_config->head_dim", 256)
        self.rms_norm_eps = self.read_cfg(float, "text_config->rms_norm_eps", 1e-5)
        self.tie_word_embeddings = self.read_cfg(bool, "text_config->tie_word_embeddings", False)
        self.vocab_size = self.read_cfg(int, "text_config->vocab_size", self.vocab_size)
        self.hybrid_layer_pattern = self.read_cfg(str, "text_config->hybrid_layer_pattern", no_default)
        self.layer_specs = parse_hybrid_layer_pattern(self.hybrid_layer_pattern)
        self.num_hidden_layers = len(self.layer_specs)

        # Clamped ReLU^2 FFN
        self.assert_cfg(str, "text_config->ffn_type", "squared_relu", True)
        self.squared_relu_tanh_clamp_scale = self.read_cfg(float, "text_config->squared_relu_tanh_clamp_scale", 16.0)

        # Wide residual
        self.wide_residual_num_streams = self.read_cfg(int, "text_config->wide_residual_num_streams", 3)
        self.wide_residual_max_forget = self.read_cfg(float, "text_config->wide_residual_max_forget", 0.1)

        # Gated DeltaProduct (GDP)
        self.gdp_n_qk_heads = self.read_cfg(int, "text_config->gdp_n_qk_heads", 24)
        self.gdp_n_v_heads = self.read_cfg(int, "text_config->gdp_n_v_heads", 24)
        assert self.gdp_n_qk_heads == self.gdp_n_v_heads, \
            f"NemoChonk GDP expects gdp_n_qk_heads == gdp_n_v_heads, got {self.gdp_n_qk_heads} vs {self.gdp_n_v_heads}"
        self.gdp_qk_head_dim = self.read_cfg(int, "text_config->gdp_qk_head_dim", 128)
        self.gdp_v_head_dim = self.read_cfg(int, "text_config->gdp_v_head_dim", 64)
        self.gdp_conv_kernel_size = self.read_cfg(int, "text_config->gdp_conv_kernel_size", 4)
        self.gdp_num_householder = self.read_cfg(int, "text_config->gdp_num_householder", 3)
        self.gdp_decay_lower_bound = self.read_cfg(float, "text_config->gdp_decay_lower_bound", None)

        # DSA Sparse MQA
        self.dsa_topk = self.read_cfg(int, "text_config->dsa_topk", 2048)
        self.dsa_n_heads = self.read_cfg(int, "text_config->dsa_n_heads", 4)
        self.dsa_head_dim = self.read_cfg(int, "text_config->dsa_head_dim", 128)
        self.dsa_norm_eps = self.read_cfg(float, "text_config->dsa_norm_eps", 1e-6)

        # Latent Shortcut MoE
        self.moe_num_experts = self.read_cfg(int, "text_config->moe_num_experts", 512)
        self.moe_num_experts_per_tok = self.read_cfg(int, "text_config->moe_num_experts_per_tok", 10)
        self.moe_routed_scale = self.read_cfg(float, "text_config->moe_routed_scale", 3.16)
        self.moe_expert_hidden_dim = self.read_cfg(int, "text_config->moe_expert_hidden_dim", 4096)
        self.moe_num_shared_experts = self.read_cfg(int, "text_config->moe_num_shared_experts", 1)
        self.moe_expert_latent_dim = self.read_cfg(int, "text_config->moe_expert_latent_dim", 768)
        self.moe_expert_latent_rms_norm = self.read_cfg(bool, "text_config->moe_expert_latent_rms_norm", True)
        self.assert_cfg(str, "text_config->moe_router_bias_space", "score", True)
        self.assert_cfg(bool, "text_config->moe_shortcut_pos1", True, True)

        # MTP draft config (optional)
        self.mtp_num_hidden_layers = self.read_cfg(int, "text_config->mtp_num_hidden_layers", 0)
        self.mtp_depth = self.read_cfg(int, "text_config->mtp_depth", 3)
        self.mtp_is_moe = self.read_cfg(bool, "text_config->mtp_is_moe", True)
        self.mtp_shortcut_moe = self.read_cfg(bool, "text_config->mtp_shortcut_moe", True)
        self.mtp_dsa_topk = self.read_cfg(int, "text_config->mtp_dsa_topk", self.dsa_topk)
        self.mtp_dsa_n_heads = self.read_cfg(int, "text_config->mtp_dsa_n_heads", self.dsa_n_heads)
        self.mtp_dsa_head_dim = self.read_cfg(int, "text_config->mtp_dsa_head_dim", self.dsa_head_dim)
        self.mtp_dsa_norm_eps = self.read_cfg(float, "text_config->mtp_dsa_norm_eps", self.dsa_norm_eps)

        # Vision config (Pixtral encoder + PatchMerger)
        self.vision = None
        self.vision_pp = None
        if has_vision:
            self._read_vision_config()

    def _read_vision_config(self):
        def unpack_patch_size(patch_temp: dict | int):
            if isinstance(patch_temp, dict):
                h, w = patch_temp.get("height"), patch_temp.get("width")
                assert w == h, f"Pixtral image preprocessor requires square patches, not {h} x {w}"
                patch_temp = h
            assert isinstance(patch_temp, int), "Unexpected type for patch_size"
            return patch_temp

        self.vision = SimpleNamespace(
            head_dim = self.read_cfg(int, "vision_config->head_dim", 128),
            num_q_heads = self.read_cfg(int, "vision_config->num_attention_heads", 16),
            num_kv_heads = self.read_cfg(int, "vision_config->num_attention_heads", 16),
            hidden_size = self.read_cfg(int, "vision_config->hidden_size", 2048),
            patch_size = unpack_patch_size(self.read_cfg(object, "vision_config->patch_size", 14)),
            num_hidden_layers = self.read_cfg(int, "vision_config->num_hidden_layers", 30),
            intermediate_size = self.read_cfg(int, "vision_config->intermediate_size", 6144),
            num_channels = self.read_cfg(int, "vision_config->num_channels", 3),
            rope_theta = self.read_cfg(float, "vision_config->rope_theta", 10000.0),
            rms_norm_eps = self.read_cfg(float, "vision_config->rms_norm_eps", 1e-5),
            spatial_merge_size = self.read_cfg(int, "spatial_merge_size", 2),
            image_token_id = self.read_cfg(int, "image_token_id", 10),
            image_break_token_id = self.read_cfg(int, "image_break_token_id", 12),
            image_end_token_id = self.read_cfg(int, "image_end_token_id", 13),
        )
        prep_path = os.path.join(self.directory, "preprocessor_config.json")
        if os.path.exists(prep_path):
            with open(prep_path, encoding = "utf8") as f:
                pp_cfg = json.load(f)
        else:
            pp_cfg = {}
        self.vision_pp = SimpleNamespace(
            image_mean = read_dict(pp_cfg, list, "image_mean", [0.48145466, 0.4578275, 0.40821073]),
            image_std = read_dict(pp_cfg, list, "image_std", [0.26862954, 0.26130258, 0.27577711]),
            patch_size = unpack_patch_size(read_dict(pp_cfg, object, "patch_size", self.vision.patch_size)),
            resample = read_dict(pp_cfg, int, "resample", 3),
            rescale_factor = read_dict(pp_cfg, float, "rescale_factor", 1.0 / 255.0),
            size = read_dict(pp_cfg, dict, "size", {"longest_edge": 1540}),
        )


class NemoChonkModel(Model):
    config_class = NemoChonkConfig

    def __init__(
        self,
        config: NemoChonkConfig,
        nemo_sand_manifest: str | None = None,
        **kwargs,
    ):
        super().__init__(config, **kwargs)
        manifest = None
        if nemo_sand_manifest is not None:
            if not isinstance(nemo_sand_manifest, (str, os.PathLike)):
                raise ValueError("nemo_sand_manifest must be a file path")
            if config.layer_map is not None or config.layer_map_str is not None:
                raise ValueError("NemoSand sidecar does not support layer maps")
            if len(config.layer_specs) < 2:
                raise ValueError("NemoSand sidecar requires at least two decoder layers")
            manifest = NemoSandManifest.load(os.fspath(nemo_sand_manifest))
            manifest.prepare_config(config)
        elif getattr(config, "nemosand_identity", None) is not None:
            # prepare_config mutates the Config, so a sidecar-less model built from it would otherwise
            # inherit the sidecar's cache fingerprint
            raise ValueError("Config was prepared for a NemoSand manifest; pass the manifest or use a fresh Config")
        self.nemosand_manifest = manifest
        lm = "model.language_model"
        head = "lm_head"

        self.modules += [
            Embedding(
                config = config,
                key = f"{lm}.embed_tokens",
                vocab_size = config.vocab_size,
                hidden_size = config.hidden_size,
                out_dtype = torch.float,
            ),
            ExpandStreams(
                config = config,
                key = f"{lm}.wide_residual_expand",
                hc_mult = config.wide_residual_num_streams,
            ),
        ]

        self.first_block_idx = len(self.modules)

        for idx, spec in enumerate(config.layer_specs):
            if manifest is not None and idx == 1:
                self.modules.append(NemoSandPreBlock(config = config, manifest = manifest))
            self.modules.append(
                nemochonk_block(
                    config = config,
                    key = f"{lm}.layers.{idx}",
                    layer_idx = idx,
                    mixer_type = spec["mixer_type"],
                    ffn_type = spec["ffn_type"],
                    single_stream = False,
                )
            )

        self.last_kv_module_idx = len(self.modules) - 1

        head_alt_key = f"{lm}.embed_tokens" if config.tie_word_embeddings else None
        self.modules += [
            WideResidual(
                config = config,
                key = f"{lm}.wide_residual_readout",
                hc_mult = config.wide_residual_num_streams,
                use_write = False,
                out_dtype = torch.float,
            ),
            RMSNorm(
                config = config,
                key = f"{lm}.norm",
                rms_norm_eps = config.rms_norm_eps,
                out_dtype = torch.half,
            ),
            Linear(
                config = config,
                key = head,
                qbits_key = "head_bits",
                alt_key = head_alt_key,
                in_features = config.hidden_size,
                out_features = config.vocab_size,
                qmap = "block",
                caps = {"logits_output": True},
            ),
        ]

        self.logit_layer_idx = len(self.modules) - 1
        self.recurrent_state_cls = GDNState
        self.calibration_all_experts = True

        has_gdp = any(spec["mixer_type"] == "gdp" for spec in config.layer_specs)
        self.caps.update({
            "supports_tp": False,
            "recurrent_states": has_gdp,
        })
        if manifest is not None:
            self.caps["prev_ids"] = 7

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        input_ids = prepare_for_attn(input_ids, params)
        if self.nemosand_manifest is not None:
            params["input_ids"] = input_ids
        if self.caps.get("recurrent_states"):
            prepare_for_recurrence(input_ids, params, self)
        return input_ids

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        p = "<s>"
        if system_prompt:
            p += f"[SYSTEM_PROMPT]{system_prompt}[/SYSTEM_PROMPT]"
        p += f"[INST]{prompt}[/INST]"
        return p


class NemoChonkVisionModel(Model):
    """Pixtral Vision Encoder + channel-major PatchMerger + GELU-tanh adapter for NemoChonk."""

    @staticmethod
    @override
    def get_additional_compiled_tensors(config: NemoChonkConfig) -> dict:
        vlm_tensors = config.stc.list_tensors(prefix = "model.vision_tower")
        mmp_tensors = config.stc.list_tensors(prefix = "model.multi_modal_projector")
        return vlm_tensors | mmp_tensors

    def __init__(
        self,
        config: NemoChonkConfig,
        **kwargs,
    ):
        super().__init__(config, **kwargs)
        self.config = config
        vt = "model.vision_tower"
        mmp = "model.multi_modal_projector"

        self.caps.update({"image_input": True})

        self.modules += [
            Conv(
                config = config,
                key = f"{vt}.patch_conv",
                in_channels = config.vision.num_channels,
                out_channels = config.vision.hidden_size,
                kernel_size = (config.vision.patch_size, config.vision.patch_size),
            ),
            RMSNorm(
                config = config,
                key = f"{vt}.ln_pre",
                rms_norm_eps = config.vision.rms_norm_eps,
            ),
        ]

        self.modules += [
            TransformerBlock(
                config = config,
                key = f"{vt}.layers.{idx}",
                layer_idx = idx,
                attn_norm = RMSNorm(
                    config = config,
                    key = f"{vt}.layers.{idx}.attention_norm",
                    rms_norm_eps = config.vision.rms_norm_eps,
                ),
                attn = Attention(
                    config = config,
                    key = f"{vt}.layers.{idx}.attention",
                    layer_idx = idx,
                    hidden_size = config.vision.hidden_size,
                    head_dim = config.vision.head_dim,
                    num_q_heads = config.vision.num_q_heads,
                    num_kv_heads = config.vision.num_kv_heads,
                    rope_settings = RopeSettings(
                        head_dim = config.vision.head_dim,
                        rope_theta = config.vision.rope_theta,
                        rope_style = RopeStyle.GPTJ,
                    ),
                    key_q = "q_proj",
                    key_k = "k_proj",
                    key_v = "v_proj",
                    key_o = "o_proj",
                    qmap = "block.attn",
                ),
                mlp_norm = RMSNorm(
                    config = config,
                    key = f"{vt}.layers.{idx}.ffn_norm",
                    rms_norm_eps = config.vision.rms_norm_eps,
                ),
                mlp = GatedMLP(
                    config = config,
                    key = f"{vt}.layers.{idx}.feed_forward",
                    hidden_size = config.vision.hidden_size,
                    intermediate_size = config.vision.intermediate_size,
                    key_gate = "w1",
                    key_up = "w3",
                    key_down = "w2",
                    activation_fn = "silu",
                    qmap = "block.mlp",
                    pad_to = 1,
                ),
            )
            for idx in range(config.vision.num_hidden_layers)
        ]

        self.modules += [
            RMSNorm(
                config = config,
                key = f"{mmp}.pre_mm_projector_norm",
                rms_norm_eps = config.vision.rms_norm_eps,
                out_dtype = torch.half,
            ),
            Mistral3PatchMerger(
                config = config,
                key = f"{mmp}.patch_merger",
                hidden_size = config.vision.hidden_size,
                merge = config.vision.spatial_merge_size,
                out_dtype = torch.half,
                key_linear = None,
            ),
            MLP(
                config = config,
                key = mmp,
                key_up = "w_in",
                key_down = "w_out",
                hidden_size = config.vision.hidden_size,
                intermediate_size = config.hidden_size,
                out_size = config.hidden_size,
                activation_fn = "gelu",
                qmap = "block",
            ),
        ]

        # Precomputed 2D RoPE frequency table (matching Pixtral / NemoChonkVisionEncoder._compute_2d_rope)
        self.max_edge_features = config.vision_pp.size["longest_edge"] // config.vision_pp.patch_size
        freqs = 1.0 / (
            config.vision.rope_theta ** (
                torch.arange(0, config.vision.head_dim, 2).float()
                / config.vision.head_dim
            )
        )
        h = torch.arange(self.max_edge_features).float()
        w = torch.arange(self.max_edge_features).float()
        freqs_h = torch.outer(h, freqs[::2])
        freqs_w = torch.outer(w, freqs[1::2])
        self.inv_freq = torch.cat(
            [
                freqs_h[:, None, :].repeat(1, self.max_edge_features, 1),
                freqs_w[None, :, :].repeat(self.max_edge_features, 1, 1),
            ],
            dim = -1,
        ).reshape(-1, config.vision.head_dim // 2)

    def preprocess(self, image: Image) -> tuple[torch.Tensor, tuple]:
        patch_2d = (
            self.config.vision_pp.patch_size * self.config.vision.spatial_merge_size,
            self.config.vision_pp.patch_size * self.config.vision.spatial_merge_size,
        )
        longest_edge = self.config.vision_pp.size["longest_edge"]
        resample = Image.Resampling(self.config.vision_pp.resample)
        image_mean = tuple(self.config.vision_pp.image_mean)
        image_std = tuple(self.config.vision_pp.image_std)
        rescale_factor = self.config.vision_pp.rescale_factor

        image = convert_to_rgb(image)
        old_size = image.size
        new_size = size_to_longest_edge_and_patch_size(image.size, (longest_edge, longest_edge), patch_2d)
        if old_size != new_size:
            image = image.resize(new_size, resample = resample)

        arr = np.array(image).astype(np.float32) * rescale_factor
        arr = normalize_image(arr, image_mean, image_std)
        arr = arr.transpose(2, 0, 1)
        return torch.from_numpy(arr).half().unsqueeze(0), new_size

    def default_load_shape_dtype(self, chunk_size):
        edge = self.config.vision_pp.size["longest_edge"]
        return (1, self.config.vision.num_channels, edge, edge), torch.half

    def default_load_params(self, max_chunk_size):
        edge_f = self.config.vision_pp.size["longest_edge"] // self.config.vision_pp.patch_size
        return {"features_size": (edge_f, edge_f)}

    def get_image_embeddings(
        self,
        tokenizer: Tokenizer,
        image: Image | list[Image],
        text_alias: str | None = None,
    ):
        if isinstance(image, list):
            assert text_alias is None, "Cannot apply single alias to list of images"
            return [self.get_image_embeddings(tokenizer, i) for i in image]

        image_tensor, prep_image_size = self.preprocess(image)
        features_size = (
            prep_image_size[1] // self.config.vision_pp.patch_size,
            prep_image_size[0] // self.config.vision_pp.patch_size,
        )

        h, w = features_size
        row_indices = torch.arange(h, dtype = torch.int).unsqueeze(1) * self.max_edge_features
        col_indices = torch.arange(w, dtype = torch.int).unsqueeze(0)
        position_ids_grid = (row_indices + col_indices).flatten().unsqueeze(0)

        embedding_tensor = self.forward(
            image_tensor,
            params = {
                "causal": False,
                "features_size": features_size,
                "inv_freq": self.inv_freq,
                "position_ids": position_ids_grid,
            },
        ).cpu().squeeze(0)

        w //= self.config.vision.spatial_merge_size
        h //= self.config.vision.spatial_merge_size
        id_break = self.config.vision.image_break_token_id
        id_end = self.config.vision.image_end_token_id
        token_string = torch.tensor([([-1] * w + [id_break]) * h + [id_end]], dtype = torch.long)

        mme = MMEmbedding(
            embeddings = embedding_tensor,
            text_alias = text_alias,
            token_string = token_string,
        )
        mme.metadata.update({
            "original_size": image.size,
            "preprocessed_size": prep_image_size,
            "model_architecture": self.config.architecture,
        })
        return mme

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        return input_ids
