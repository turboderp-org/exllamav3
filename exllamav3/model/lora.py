"""
LoRA (Low-Rank Adaptation) support for ExLlamaV3.

Loads PEFT-format LoRA adapters and applies them at runtime without
modifying base model weights. Multiple adapters can be loaded
simultaneously; all loaded adapters are applied during forward pass.

Usage::

    lora = LoRA.from_directory(model, "/path/to/peft-adapter")
    # All generation now includes this adapter's contribution
    response = generator.generate(prompt = "Hello", ...)
    # Unload to revert to base model
    lora.unload()

Compatible with adapters trained via PEFT/Unsloth on the full-precision
base model. LoRA weights are applied on top of the dequantized output
of each target linear layer.
"""

from __future__ import annotations
import os
import json
import math
import re
import torch
from safetensors.torch import load_file as safe_load_file
from ..modules.linear import Linear, bump_runtime_lora_epoch

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import Model


_SUPPORTED_LORA_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

_TEXT_LAYER_PREFIXES = frozenset({
    "model",
    "language_model",
    "model.language_model",
    "language_model.model",
})


def _text_layers_suffix(path: str) -> str | None:
    if path.startswith("layers."):
        return path
    idx = path.find(".layers.")
    if idx >= 0 and path[:idx] in _TEXT_LAYER_PREFIXES:
        return path[idx + 1:]
    return None


def _resolve_target(
    full_path: str,
    modules_dict: dict,
    layers_suffix_map: dict[str, tuple[str, Linear] | None],
) -> tuple[str | None, Linear | None]:
    """Resolve a PEFT module path to a Linear module without arbitrary suffix stripping."""
    if full_path in modules_dict:
        mod = modules_dict[full_path]
        return (full_path, mod) if isinstance(mod, Linear) else (None, None)

    candidates: list[str] = []
    if full_path.startswith("base_model.model."):
        candidates.append(full_path[len("base_model.model."):])
        candidates.append(full_path[len("base_model."):])
    elif full_path.startswith("base_model."):
        candidates.append(full_path[len("base_model."):])

    for idx, cand in enumerate(candidates):
        if cand in modules_dict:
            # For base_model.model.<layers>, don't let the base_model.-only fallback bypass
            # ambiguity when multiple text-backbone prefixes share the same layers.* suffix.
            if idx > 0:
                suf = _text_layers_suffix(cand)
                if suf is not None and layers_suffix_map.get(suf) is None:
                    return None, None
            mod = modules_dict[cand]
            return (cand, mod) if isinstance(mod, Linear) else (None, None)

    suf = _text_layers_suffix(candidates[0] if candidates else full_path)
    if suf is not None:
        match = layers_suffix_map.get(suf)
        if match is not None:
            return match

    return None, None


def _validate_lora_width(
    adapter_name: str,
    key: str,
    module_key: str,
    half: str,
    dim_label: str,
    actual: int,
    unpadded: int,
    padded: int,
) -> None:
    if actual not in (unpadded, padded):
        expected = f"{unpadded}" if unpadded == padded else f"{unpadded} (unpadded) or {padded} (padded)"
        raise ValueError(
            f"LoRA '{adapter_name}': {key} ({half}) for '{module_key}' has {dim_label} width "
            f"{actual}, expected {expected}"
        )


def _pad_lora_width(tensor: torch.Tensor, target_width: int) -> torch.Tensor:
    if tensor.shape[1] == target_width:
        return tensor
    padded = torch.zeros(tensor.shape[0], target_width, dtype=tensor.dtype, device=tensor.device)
    padded[:, :tensor.shape[1]] = tensor
    return padded


class LoRA:
    """
    LoRA adapter loaded from PEFT format.

    Stores A in PEFT's native ``[r, in]`` orientation and B pre-transposed
    and pre-scaled to ``[r, out]`` on target Linear modules. During forward
    pass, Linear.forward() computes: ``output += input @ A.T @ B`` for each
    loaded adapter.

    All resolved targets, tensor ranks, dtypes (fp16/bf16/fp32), shapes (exact
    unpadded width or module's padded width), and A/B pairing are validated
    before any tensor is attached to the model; any validation failure or
    tensor-parallel sliced target raises ``ValueError`` without mutating target
    modules or bumping the runtime LoRA epoch. Unmatched LoRA keys are
    recorded in ``skipped_keys``.
    """

    @staticmethod
    def from_directory(
            model: Model,
            directory: str,
            lora_scaling: float = 1.0,
    ) -> LoRA:
        """
        Load LoRA adapter from a PEFT directory.

        :param model:
            Loaded ExLlamaV3 model instance.

        :param directory:
            Path to directory containing adapter_config.json and
            adapter_model.safetensors (or .bin).

        :param lora_scaling:
            Additional scaling factor applied on top of alpha/r.
        """
        config_path = os.path.join(directory, "adapter_config.json")
        weights_st = os.path.join(directory, "adapter_model.safetensors")
        weights_bin = os.path.join(directory, "adapter_model.bin")

        if os.path.exists(weights_st):
            return LoRA(model, config_path, weights_st, lora_scaling)
        if os.path.exists(weights_bin):
            return LoRA(model, config_path, weights_bin, lora_scaling)
        raise FileNotFoundError(f"No LoRA adapter found in {directory}")

    @torch.inference_mode()
    def __init__(
            self,
            model: Model,
            config_path: str,
            weights_path: str,
            lora_scaling: float = 1.0,
    ):
        self.target_modules = {}
        self.skipped_keys: list[str] = []
        self.name = os.path.basename(os.path.dirname(config_path))

        # Read adapter config
        with open(config_path, encoding="utf8") as f:
            config = json.load(f)

        raw_r = config["r"]
        if isinstance(raw_r, bool) or not isinstance(raw_r, int) or raw_r <= 0:
            raise ValueError(f"LoRA '{self.name}': adapter config 'r' must be a positive integer, got {raw_r!r}")
        self.lora_r = raw_r
        self.lora_alpha = float(config["lora_alpha"])
        self.use_rslora = bool(config.get("use_rslora", False))
        # Per-module alpha overrides (PEFT alpha_pattern: regex -> alpha).
        # Per-module ranks need no config: each module's rank is read off its
        # own lora_A/lora_B tensor shape below, so rank_pattern adapters
        # (e.g. a smaller rank on MoE routed experts) scale correctly.
        self.alpha_pattern = {k: float(v)
                              for k, v in config.get("alpha_pattern", {}).items()}
        self.user_scaling = lora_scaling

        effective_alpha = self.lora_alpha
        if self.use_rslora:
            effective_alpha *= math.sqrt(self.lora_r)

        # Global scaling (config-level r/alpha) -- reported in the load line and
        # correct for uniform-rank adapters; mixed-rank/alpha modules get their
        # own value from _module_scaling.
        self.lora_scaling = lora_scaling * effective_alpha / self.lora_r

        if config.get("fan_in_fan_out", False):
            raise ValueError("fan_in_fan_out mode is not supported")

        # Build modules dict if needed
        if model.modules_dict is None:
            model.modules_dict = {m.key: m for m in model}

        # Fallback suffix map keyed by "layers.<rest>" -> unique Linear, restricted to text-backbone
        # prefixes so text-only PEFT adapters (model.layers.*) match VL checkpoints
        # (model.language_model.layers.*, language_model.model.layers.*) and vice versa without
        # cross-matching vision, audio, or MTP towers that also contain ".layers.".
        layers_suffix_map: dict[str, tuple[str, Linear] | None] = {}
        for mkey, mod in model.modules_dict.items():
            if not isinstance(mod, Linear):
                continue
            suf = _text_layers_suffix(mkey)
            if suf is not None:
                layers_suffix_map[suf] = None if suf in layers_suffix_map else (mkey, mod)

        # Load weights
        if weights_path.endswith(".safetensors"):
            raw_tensors = safe_load_file(weights_path, device="cpu")
        else:
            raw_tensors = torch.load(weights_path, map_location="cpu", weights_only=True)

        skipped_keys: list[str] = []
        tp_skipped: list[str] = []
        staged: dict[str, dict] = {}

        # Stage and validate every resolved tensor before mutating any target module.
        for key, tensor in raw_tensors.items():
            # Skip non-LoRA keys (e.g. modules_to_save, original_module)
            if ".lora_A." not in key and ".lora_B." not in key:
                continue

            full_path, lora_half = self._parse_key(key)
            if full_path is None:
                skipped_keys.append(key)
                continue

            module_key, target = _resolve_target(full_path, model.modules_dict, layers_suffix_map)
            if target is None:
                skipped_keys.append(key)
                continue

            # Tensor-parallel sliced modules are not supported
            if target.is_sliced:
                tp_skipped.append(key)
                continue

            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or tensor.dtype not in _SUPPORTED_LORA_DTYPES:
                actual_desc = (
                    f"{type(tensor).__name__}"
                    if not isinstance(tensor, torch.Tensor)
                    else f"shape={tuple(tensor.shape)}, dtype={tensor.dtype}"
                )
                raise ValueError(
                    f"LoRA '{self.name}': {key} ({lora_half}) for '{module_key}' must be a 2D "
                    f"fp16/bf16/fp32 tensor, got {actual_desc}"
                )

            entry = staged.setdefault(module_key, {"target": target})
            if lora_half in entry:
                prev_key = entry[lora_half][0]
                raise ValueError(
                    f"LoRA '{self.name}': duplicate {lora_half} tensors for '{module_key}': "
                    f"{prev_key} and {key}"
                )

            if lora_half == "lora_A":
                rank, in_dim = tensor.shape
                if rank <= 0:
                    raise ValueError(
                        f"LoRA '{self.name}': {key} (lora_A) for '{module_key}' must have positive rank, got {rank}"
                    )
                _validate_lora_width(
                    self.name, key, module_key, lora_half, "input",
                    in_dim, target.in_features_unpadded, target.in_features,
                )
            else:
                out_dim, rank = tensor.shape
                if rank <= 0:
                    raise ValueError(
                        f"LoRA '{self.name}': {key} (lora_B) for '{module_key}' must have positive rank, got {rank}"
                    )
                _validate_lora_width(
                    self.name, key, module_key, lora_half, "output",
                    out_dim, target.out_features_unpadded, target.out_features,
                )

            entry[lora_half] = (key, full_path, tensor)

        if tp_skipped:
            sample = ", ".join(tp_skipped[:5])
            suffix = ", ..." if len(tp_skipped) > 5 else ""
            raise ValueError(
                f"LoRA '{self.name}': tensor-parallel sliced targets are not supported "
                f"({len(tp_skipped)} tensors: {sample}{suffix})"
            )

        for module_key, entry in staged.items():
            has_a = "lora_A" in entry
            has_b = "lora_B" in entry
            if not (has_a and has_b):
                missing_half = "lora_B" if has_a else "lora_A"
                present_key = entry["lora_A"][0] if has_a else entry["lora_B"][0]
                raise ValueError(
                    f"LoRA '{self.name}': missing {missing_half} tensor for '{module_key}' "
                    f"(paired with {present_key})"
                )
            key_a, _, tensor_a = entry["lora_A"]
            key_b, _, tensor_b = entry["lora_B"]
            rank_a = tensor_a.shape[0]
            rank_b = tensor_b.shape[1]
            if rank_a != rank_b:
                raise ValueError(
                    f"LoRA '{self.name}': rank mismatch for '{module_key}': "
                    f"{key_a} has rank {rank_a}, {key_b} has rank {rank_b}"
                )

        # Prepare all tensors before attaching so any conversion/device error leaves targets untouched.
        # PEFT stores lora_A as [rank, in_features] and lora_B as [out_features, rank].
        # A is kept as is: Linear.apply_lora computes x @ A.T @ B (a free transposed view).
        # B is transposed to [rank, out_features] and pre-scaled in fp32 before casting to fp16
        # so small/large scales don't underflow or overflow. Per-module rank comes from the tensor
        # shape (not config r) so rank_pattern adapters scale per-module.
        # Exact unpadded widths are zero-padded to the target Linear's padded width.
        prepared: list[tuple[str, Linear, torch.Tensor, torch.Tensor]] = []
        for module_key, entry in staged.items():
            target = entry["target"]
            _, _, tensor_a = entry["lora_A"]
            _, full_path_b, tensor_b = entry["lora_B"]

            if tensor_a.dtype != torch.float16:
                tensor_a = tensor_a.to(torch.float16)
            tensor_a = _pad_lora_width(tensor_a.contiguous(), target.in_features).to(target.device)

            scaling = self._module_scaling(full_path_b, tensor_b.shape[1])
            if scaling != 1.0:
                tensor_b = tensor_b.float() * scaling
            if tensor_b.dtype != torch.float16:
                tensor_b = tensor_b.to(torch.float16)
            tensor_b = _pad_lora_width(tensor_b.T.contiguous(), target.out_features).to(target.device)

            prepared.append((module_key, target, tensor_a, tensor_b))

        for module_key, target, tensor_a, tensor_b in prepared:
            target.lora_a_tensors[self] = tensor_a
            target.lora_b_tensors[self] = tensor_b
            self.target_modules[module_key] = target

        self.skipped_keys = skipped_keys
        loaded = 2 * len(prepared)

        if loaded:
            bump_runtime_lora_epoch()

        print(
            f" -- LoRA '{self.name}': loaded {loaded} tensors "
            f"(r={self.lora_r}, alpha={self.lora_alpha:.0f}, "
            f"scaling={self.lora_scaling:.4f})"
        )
        if skipped_keys:
            print(
                f" -- LoRA '{self.name}': skipped {len(skipped_keys)} "
                f"unmatched keys"
            )

        expert_pat = re.compile(r"\.experts\.\d+\.")
        n_expert = sum(1 for k in self.target_modules if expert_pat.search(k))
        if n_expert:
            print(
                f" -- LoRA '{self.name}': {n_expert} target modules are routed-"
                f"expert projections; MoE layers will use the unfused per-expert "
                f"path while this adapter is loaded (slower decode -- merge the "
                f"adapter for deployment)"
            )

        # Hand the adapter to the graph-captured decode paths now (one graph re-record for the
        # whole model) rather than module by module on the first decode step
        self._sync_graphs()

    def _module_scaling(self, full_path: str, module_r: int) -> float:
        """
        Effective B pre-scale for one module: ``user_scaling * alpha / r`` with
        the module's own rank (taken from its tensor shape by the caller) and
        any ``alpha_pattern`` override (PEFT matching rule: ``(^|.*\\.)pattern$``).
        Equals the global ``lora_scaling`` for a uniform-rank adapter.
        """
        alpha = self.lora_alpha
        for pat, a in self.alpha_pattern.items():
            if re.match(rf"(^|.*\.){pat}$", full_path):
                alpha = a
                break
        if self.use_rslora:
            alpha *= math.sqrt(module_r)
        return self.user_scaling * alpha / module_r

    @staticmethod
    def _parse_key(key: str) -> tuple[str | None, str | None]:
        """
        Parse PEFT tensor key to (full_path, lora_half).

        Returns the full dotted path before lora_A/lora_B and the half
        name. The caller resolves this path against model modules by exact
        match, single PEFT-prefix strip (``base_model.model.`` / ``base_model.``),
        or unique text-backbone ``.layers.`` suffix bridging.

            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
            -> ("base_model.model.model.layers.0.self_attn.q_proj", "lora_A")
        """
        parts = key.split(".")
        for j, p in enumerate(parts):
            if p in ("lora_A", "lora_B"):
                full_path = ".".join(parts[:j])
                if not full_path:
                    return None, None
                return full_path, p
        return None, None

    def _sync_graphs(self):
        """Mirror the attached state of every target Linear into its C++ linear (Linear.lora_sync), so the
        captured decode graphs pick the adapter up, or drop it, on their next run."""
        for target in self.target_modules.values():
            sync = getattr(target, "lora_sync", None)
            if sync is not None:
                sync()

    def unload(self):
        """Remove this adapter's tensors from all target modules."""
        for target in self.target_modules.values():
            target.lora_a_tensors.pop(self, None)
            target.lora_b_tensors.pop(self, None)
        if self.target_modules:
            bump_runtime_lora_epoch()
            self._sync_graphs()
        self.target_modules = {}
