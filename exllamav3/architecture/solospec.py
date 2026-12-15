from __future__ import annotations
import json
import os
import uuid
import weakref
import torch

from ..model.config import Config, InferParams
from ..model.model import Model
from ..model.lora import LoRA
from ..modules.linear import Linear

"""
SoloSpec chain-mode self-speculative diffusion drafter (NVlabs/SoloSpec):

Turns a frozen target LLM into its own parallel diffusion drafter via a PEFT LoRA adapter
(for Qwen3.8-27B-SoloSpec: rank-128 on the 16 full-attention o_proj + 48 GatedDeltaNet out_proj
projections).

  - Draft pass: runs on the target model with `use_lora=True` and bidirectional full attention
    (`causal=False`) over a block of width `draft_width` (default 32):
      pos 0:               embedding of the pending anchor token
      pos 1..carry_len:    top-k soft-embedding carry from the previous verifier's unverified tail
      pos 1+carry_len..:   embedding of `mask_token` (`<|fim_pad|>`)
    Mutated GDN recurrent states are discarded immediately via `GDNState.discard()` (conv-only
    rewind, base recurrent row untouched); scratch KV entries past `kv_position` are overwritten
    by the causal verification pass immediately afterwards.
  - Verification & prefill passes: `draft_verifier_params = {"use_lora": False}` keeps the base
    weights active with zero CUDA-graph invalidation (`graph[0]` base vs `graph[1]` adapted).
"""


def is_solospec_dir(directory: str) -> bool:
    """Return True if `directory` looks like a SoloSpec PEFT adapter checkpoint (no config.json)."""
    if os.path.exists(os.path.join(directory, "config.json")):
        return False
    adapter_cfg = os.path.join(directory, "adapter_config.json")
    if not os.path.exists(adapter_cfg):
        return False
    manifest_path = os.path.join(directory, "manifest.json")
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, encoding = "utf8") as f:
                fmt = str(json.load(f).get("format", "")).lower()
            if "solospec" in fmt:
                return True
        except (OSError, ValueError):
            pass
    # Also allow trainer-saved SoloSpec LoRA dirs marked explicitly in adapter_config.json
    try:
        with open(adapter_cfg, encoding = "utf8") as f:
            cfg = json.load(f)
        if cfg.get("solospec") or cfg.get("solospec_config"):
            return True
    except (OSError, ValueError):
        pass
    return False


class SoloSpecConfig(Config):
    arch_string = "SoloSpec"

    def get_model_classes(self):
        return {"text": SoloSpecModel}

    def __init__(self, directory: str, **kwargs):
        # Bypass Config.__init__ (no HF config.json / SafetensorsCollection needed: LoRA loads the adapter)
        self.directory = directory
        self.architecture = self.arch_string
        self.model_classes = {"text": SoloSpecModel}
        self.infer_params = InferParams()
        self.stc = None
        self.layer_map = None
        self.layer_map_str = None
        self.uuid = uuid.uuid4()
        self.load_isq = False
        self.bos_token_id = None
        self.eos_token_id = None
        self.eos_token_id_list = []
        self.pad_token_id = None
        self.image_token_id = None
        self.num_hidden_layers = 0
        self.head_dim = -1
        self.num_q_heads = -1
        self.num_kv_heads = -1
        self.pos_encoding_mode = "NONE"
        self.max_position_embeddings = 0
        self.g_rope = None

        adapter_cfg_path = os.path.join(directory, "adapter_config.json")
        self.config_filename = adapter_cfg_path
        with open(adapter_cfg_path, encoding = "utf8") as f:
            self.config_dict = json.load(f)

        manifest_path = os.path.join(directory, "manifest.json")
        if os.path.exists(manifest_path):
            with open(manifest_path, encoding = "utf8") as f:
                self.manifest = json.load(f)
        else:
            self.manifest = {}

        self.lora_r = int(self.config_dict["r"])
        self.lora_alpha = float(self.config_dict["lora_alpha"])

        # Derive native block width from litetree/config.json (depth + 1) if present, else 32
        default_block = 32
        lt_cfg_path = os.path.join(directory, "litetree", "config.json")
        if os.path.exists(lt_cfg_path):
            try:
                with open(lt_cfg_path, encoding = "utf8") as f:
                    lt_cfg = json.load(f)
                if "depth" in lt_cfg:
                    default_block = int(lt_cfg["depth"]) + 1
            except (OSError, ValueError):
                pass

        ss_cfg = self.config_dict.get("solospec_config") or {}
        self.block_size = int(ss_cfg.get("block_size", self.config_dict.get("block_size", default_block)))
        self.mask_token = str(ss_cfg.get("mask_token", self.config_dict.get("mask_token", "<|fim_pad|>")))
        self.carry_topk = int(ss_cfg.get("carry_topk", self.config_dict.get("carry_topk", 8)))

        # Populated from target on attach_to()
        self.vocab_size = 0
        self.hidden_size = 0


class SoloSpecModel(Model):
    config_class = SoloSpecConfig

    def __init__(self, config: SoloSpecConfig, **kwargs):
        super().__init__(config, **kwargs)
        self.modules = []
        self.logit_layer_idx = None
        self.last_kv_module_idx = None
        self.block_size = config.block_size

        self.caps.update({
            "supports_tp": False,
            "attach_target": True,
            "load_with_target": True,
            "draft_uses_target_cache": True,
            "solospec_draft": True,
            "block_draft": True,
            # Default width 16 (1 anchor + 15 drafted) keeps both draft and verify passes inside
            # BC_Attention / BC_GatedDeltaNetSplit MAX_QLEN=16 CUDA graphs; users can pass -ndt 31
            # for full block_size=32 drafting.
            "default_draft_size": min(15, max(1, config.block_size - 1)),
            "autosplit_load_fwd": False,
        })
        # Target prefill & verification passes keep SoloSpec's LoRA disabled without invalidating graphs
        self.draft_verifier_params = {"use_lora": False}

        self.attached_model = None
        self.lora: LoRA | None = None
        self.mask_token_id: int | None = None
        self.vocab_limit: int | None = None
        self._mask_emb: torch.Tensor | None = None

    def attach_to(self, target: Model):
        assert not target.loaded_tp, "SoloSpec: tensor-parallel targets are not supported"
        # Reject unrelated LoRAs attached on the target: SoloSpec toggles params["use_lora"] per pass
        for m in target:
            if isinstance(m, Linear) and m.lora_a_tensors:
                foreign = [k for k in m.lora_a_tensors if k is not self.lora]
                if foreign:
                    raise RuntimeError(
                        "SoloSpec drafting cannot be combined with another runtime LoRA on the target model "
                        "(SoloSpec toggles use_lora per pass between drafting and verification)"
                    )
        self.attached_model = weakref.ref(target)
        self.config.vocab_size = target.config.vocab_size
        self.config.hidden_size = target.config.hidden_size
        embed_vocab = getattr(target.modules[0], "vocab_size", None) if target.modules else None
        unpadded = getattr(target.config, "unpadded_vocab_size", None)
        limits = [v for v in (target.config.vocab_size, embed_vocab, unpadded) if v]
        self.vocab_limit = min(limits) if limits else None

    def modules_with_target(self, target: Model) -> dict[int, list]:
        return {}

    def target_source_keys(self) -> set[str]:
        return set()

    def load_with_target(self, target: Model):
        """Attach SoloSpec's LoRA adapter to the loaded target model, placing each tensor on its target's device."""
        assert not target.loaded_tp, "SoloSpec: tensor-parallel targets are not supported"
        if self.lora is None:
            self.lora = LoRA.from_directory(target, self.config.directory)
        # Keep the target running base weights by default (baseline generators, prefill, verification);
        # only SoloSpec's draft pass explicitly enables params["use_lora"] = True.
        target.default_use_lora = False
        self.attached_model = weakref.ref(target)
        self.active_devices = list(target.active_devices)

    def resolve_mask_token(self, tokenizer) -> int:
        if self.mask_token_id is not None:
            return self.mask_token_id
        mask_tok = self.config.mask_token
        mid = tokenizer.single_id(mask_tok)
        if mid is None or mid < 0:
            raise ValueError(f"SoloSpec: target tokenizer does not define mask token {mask_tok!r}")
        self.mask_token_id = int(mid)
        self._mask_emb = None
        return self.mask_token_id

    @torch.inference_mode()
    def build_draft_embeddings(
        self,
        target: Model,
        anchor_ids: torch.Tensor,
        carries: list[tuple[torch.Tensor, torch.Tensor] | None],
        draft_width: int,
    ) -> torch.Tensor:
        """
        Build the (bsz, draft_width, hidden_size) soft-embedding input for a SoloSpec draft pass:
          pos 0:               anchor token embedding
          pos 1..1+carry_len:  weighted sum of top-k carried token embeddings from the previous verifier
          pos 1+carry_len..:   mask token embedding
        """
        assert self.mask_token_id is not None, "SoloSpec: resolve_mask_token() must be called before drafting"
        embed = target.modules[0]
        edev = embed.device
        bsz = anchor_ids.shape[0]

        # Cache single mask embedding row (1, 1, hidden) on the embedding device
        if self._mask_emb is None or self._mask_emb.device != edev:
            mask_t = torch.tensor([[self.mask_token_id]], dtype = torch.long, device = edev)
            self._mask_emb = embed.forward(mask_t, {})

        mask_emb = self._mask_emb
        inputs = mask_emb.expand(bsz, draft_width, -1).clone()

        # Position 0: anchor token embeddings (never use non_blocking on D2H when embedding is on CPU)
        nb = (edev.type == "cuda")
        anc_emb = embed.forward(anchor_ids.to(edev, non_blocking = nb), {})
        inputs[:, 0:1, :] = anc_emb

        # Positions 1..1+carry_len: verifier tail top-k soft embeddings
        max_carry = draft_width - 1
        if max_carry > 0:
            for b, carry in enumerate(carries):
                if carry is None:
                    continue
                c_ids, c_weights = carry
                c_len = min(c_ids.shape[0], max_carry)
                if c_len <= 0:
                    continue
                ids_slice = c_ids[:c_len].to(edev, non_blocking = nb)            # (c_len, K)
                w_slice = c_weights[:c_len].to(edev, dtype = mask_emb.dtype, non_blocking = nb)
                # Embed flattened (1, c_len * K) in one lookup, then contract along K
                emb_flat = embed.forward(ids_slice.reshape(1, -1), {})            # (1, c_len * K, H)
                emb_k = emb_flat.view(c_len, ids_slice.shape[1], -1)
                soft = (emb_k * w_slice.unsqueeze(-1)).sum(dim = 1)               # (c_len, H)
                inputs[b, 1:1 + c_len, :] = soft

        return inputs

    def unload(self):
        if self.lora is not None:
            self.lora.unload()
            self.lora = None
        target = self.attached_model() if self.attached_model is not None else None
        if target is not None:
            target.default_use_lora = True
        self._mask_emb = None
        self.active_devices = []
        self.output_device = None
        for ref in self.cache_weakrefs.values():
            cache = ref()
            if cache is not None:
                cache.initialized = False
