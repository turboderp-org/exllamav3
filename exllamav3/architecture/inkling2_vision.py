from __future__ import annotations
import json
import os
from types import SimpleNamespace
import torch
from PIL import Image
from typing_extensions import override
from ..model.config import Config, no_default
from ..model.model import Model
from ..modules import Attention, LayerNorm, Linear, MLP, TransformerBlock
from ..modules.arch_specific.inkling2_vl import Inkling2VisionAdapter, Inkling2VisionEmbedder
from ..tokenizer import MMEmbedding, Tokenizer
from ..util.file import read_dict
from ..util.rope import RopeSettings, RopeStyle
from .mm_processing.inkling2 import (
    inkling2_bilinear_pos_emb,
    inkling2_patchify,
    inkling2_rope_grid_2d,
    inkling2_to_rgb,
)

# Inkling 2 vision tower. Reference: transformers models/inkling2 (Inkling2VisionModel).
#
# A ViT over native patches with a class token per image, a learned position table resampled to the image's
# grid, axial rotary embeddings, layer scale on both sublayers and no final norm; the patch states of each
# 2x2 square are concatenated and projected to one language-model embedding. Images are not resized: one
# embedding per 40x40 pixel cell, whatever the image's size.


def read_inkling2_vision_config(config: Config, key_prefix: str = "model.visual"):
    """
    The tower's settings, or None when the directory does not carry its tensors
    """
    config_dict = config.read_cfg(dict, "vision_config", None)
    if config_dict is None or not config.stc.has_tensor(f"{key_prefix}.proj_out.weight") \
            and not config.stc.has_tensor(f"{key_prefix}.proj_out.trellis"):
        return None
    v = SimpleNamespace(**{
        k: read_dict(config_dict, t, k, no_default)
        for k, t in [
            ("hidden_size", int),
            ("num_hidden_layers", int),
            ("num_attention_heads", int),
            ("native_patch_size", int),
            ("adapter_merge_size", int),
            ("projection_hidden_dim", int),
            ("posemb_grid_size", int),
        ]
    })
    v.layer_norm_eps = read_dict(config_dict, float, "layer_norm_eps", 1e-5)
    v.mlp_ratio = read_dict(config_dict, float, "mlp_ratio", 4.0)
    v.rope_theta = read_dict(config_dict, float, "rope_parameters->rope_theta", 10000.0)
    assert not read_dict(config_dict, bool, "projector_bias", False), \
        "Expected vision_config->projector_bias to be false"
    assert read_dict(config_dict, str, "hidden_act", "gelu") == "gelu", \
        "Expected vision_config->hidden_act to be 'gelu'"
    v.num_channels = 3
    v.head_dim = v.hidden_size // v.num_attention_heads
    v.intermediate_size = int(v.hidden_size * v.mlp_ratio)
    v.patch_dim = v.num_channels * v.native_patch_size ** 2
    v.cell_size = v.native_patch_size * v.adapter_merge_size

    # Preprocessing: only the normalization is configurable
    pp = {}
    prep_path = os.path.join(config.directory, "processor_config.json")
    if os.path.exists(prep_path):
        with open(prep_path, encoding = "utf8") as f:
            pp = read_dict(json.load(f), dict, "image_processor", {})
    mean, std = read_dict(pp, list, "image_mean", [0.5] * 3), read_dict(pp, list, "image_std", [0.5] * 3)
    assert len(set(mean)) == 1 and len(set(std)) == 1, "Expected one image mean and std for all channels"
    v.image_mean, v.image_std = float(mean[0]), float(std[0])
    return v


class Inkling2VisionModel(Model):

    @staticmethod
    @override
    def get_additional_compiled_tensors(config: Config) -> dict:
        return config.stc.list_tensors(prefix = "model.visual")

    def __init__(
        self,
        config: Config,
        key_prefix: str = "model.visual",
        **kwargs
    ):
        super().__init__(config, **kwargs)
        self.config = config
        self.caps.update({
            "image_input": True,
            "default_vision_bits": 6,
            "supports_tp": False,
        })
        v = self.config.vision
        tower = f"{key_prefix}.backbone"

        self.modules += [
            Inkling2VisionEmbedder(
                config = config,
                key = f"{tower}.embeddings",
                hidden_size = v.hidden_size,
                patch_dim = v.patch_dim,
            ),
            LayerNorm(
                config = config,
                key = f"{tower}.ln_pre",
                layernorm_eps = v.layer_norm_eps,
            ),
        ]

        for idx in range(v.num_hidden_layers):
            key = f"{tower}.layers.{idx}"
            self.modules += [
                TransformerBlock(
                    config = config,
                    key = key,
                    layer_idx = idx,
                    attn_norm = LayerNorm(
                        config = config,
                        key = f"{key}.ln_1",
                        layernorm_eps = v.layer_norm_eps,
                    ),
                    attn = Attention(
                        config = config,
                        key = f"{key}.self_attn",
                        layer_idx = idx,
                        hidden_size = v.hidden_size,
                        head_dim = v.head_dim,
                        num_q_heads = v.num_attention_heads,
                        num_kv_heads = v.num_attention_heads,
                        # One angle per interleaved pair, from the per-image table in params["inv_freq"]
                        rope_settings = RopeSettings(
                            head_dim = v.head_dim // 2,
                            rope_theta = v.rope_theta,
                            rope_style = RopeStyle.GPTJ,
                        ),
                        key_q = "q_proj",
                        key_k = "k_proj",
                        key_v = "v_proj",
                        key_o = "out_proj",
                        qmap = "block.attn",
                        out_dtype = torch.float,
                    ),
                    mlp_norm = LayerNorm(
                        config = config,
                        key = f"{key}.ln_2",
                        layernorm_eps = v.layer_norm_eps,
                    ),
                    mlp = MLP(
                        config = config,
                        key = f"{key}.mlp",
                        hidden_size = v.hidden_size,
                        intermediate_size = v.intermediate_size,
                        key_up = "c_fc",
                        key_down = "c_proj",
                        activation_fn = "gelu_exact",
                        qmap = "block.mlp",
                        out_dtype = torch.float,
                        pad_to = 1,
                    ),
                    # Layer scale
                    key_attn_resid_scalar = "ls_1.gamma",
                    key_mlp_resid_scalar = "ls_2.gamma",
                )
            ]

        self.modules += [
            Inkling2VisionAdapter(
                config = config,
                key = f"{key_prefix}.proj_in",
                in_size = v.hidden_size * v.adapter_merge_size ** 2,
                out_size = v.projection_hidden_dim,
                merge_size = v.adapter_merge_size,
                qmap = "block",
                out_dtype = torch.half,
            ),
            Linear(
                config = config,
                key = f"{key_prefix}.proj_out",
                in_features = v.projection_hidden_dim,
                out_features = config.hidden_size,
                qmap = "block",
                out_dtype = torch.half,
                pad_to = 1,
            ),
        ]


    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        return input_ids


    def default_load_shape_dtype(self, chunk_size):
        v = self.config.vision
        side = v.posemb_grid_size
        return (1, side * side, v.patch_dim), torch.half


    def default_load_params(self, max_chunk_size):
        v = self.config.vision
        side = v.posemb_grid_size // v.adapter_merge_size
        return self.make_vision_params((side, side))


    def make_vision_params(self, grid: tuple) -> dict:
        """
        grid: (rows, cols) of the image in language-model tokens
        """
        v = self.config.vision
        rows, cols = grid
        gh, gw = rows * v.adapter_merge_size, cols * v.adapter_merge_size
        bilinear_indices, bilinear_weights = inkling2_bilinear_pos_emb(gh, gw, v.posemb_grid_size)
        return {
            "causal": False,
            "vision_grid": (rows, cols),
            "inv_freq": inkling2_rope_grid_2d(gh, gw, v.head_dim, v.rope_theta),
            "bilinear_indices": bilinear_indices,
            "bilinear_weights": bilinear_weights,
        }


    def preprocess(self, image: Image.Image) -> (torch.Tensor, tuple):
        v = self.config.vision
        patches, grid = inkling2_patchify(
            inkling2_to_rgb(image),
            v.native_patch_size,
            v.adapter_merge_size,
            v.image_mean,
            v.image_std,
        )
        return patches.half(), grid


    def get_image_embeddings(
        self,
        tokenizer: Tokenizer,
        image: Image.Image | list[Image.Image],
        text_alias: str | None = None,
    ):
        if isinstance(image, list):
            assert text_alias is None, "Cannot apply a single alias to a list of images"
            return [self.get_image_embeddings(tokenizer, i) for i in image]

        v = self.config.vision
        image_tensor, grid = self.preprocess(image)
        embedding_tensor = self.forward(
            image_tensor.unsqueeze(0),
            params = self.make_vision_params(grid),
        ).cpu()

        # The image marker, then one embedding per cell in raster order; rows are not delimited
        num_emb_tokens = embedding_tensor.shape[1]
        id_marker = tokenizer.single_id("<|content_image|>")
        token_string = torch.tensor([[id_marker] + [-1] * num_emb_tokens], dtype = torch.long)

        mme = MMEmbedding(
            embeddings = embedding_tensor[0],
            text_alias = text_alias,
            token_string = token_string,
        )
        mme.metadata.update({
            "original_size": image.size,
            "preprocessed_size": (grid[1] * v.cell_size, grid[0] * v.cell_size),
            "model_architecture": self.config.architecture,
        })
        return mme
