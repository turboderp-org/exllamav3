from __future__ import annotations
from typing_extensions import override
import os
import torch
from torch import nn
from ..model.config import Config
from . import Module
from ..ext import exllamav3_ext as ext
from ..model.model_tp_alloc import TPAllocation
from ..tokenizer.mm_embedding import FIRST_MM_EMBEDDING_INDEX

class RMSNorm(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        rms_norm_eps: float,
        tensor_weight_suffix: bool = True,
        out_dtype: torch.dtype | None = None,
        qmap: str | None = None,
        constant_bias: float = 0.0,
        constant_scale: float = 1.0,
        span_heads: bool = False,
        unweighted: bool = False,
        groups: int = 1,
        alt_keys: list[str] | None = None,
        skip_mm_embeddings: bool = False,
    ):
        super().__init__(config, key, None)
        assert qmap is None, "No quant scheme for RMSNorm"
        self.module_name = "RMSNorm"

        self.weight = None
        self.rms_norm_eps = rms_norm_eps
        self.out_dtype = out_dtype
        self._numel = None
        self.constant_bias = constant_bias
        self.constant_scale = constant_scale
        self.span_heads = span_heads
        self.unweighted = unweighted
        # Grouped norm (PLE/hyper-connection stream stacks): the weight holds `groups` rows of
        # (numel / groups) channels, selected per input row by (row % groups); the rms itself is
        # per row as always. Input (..., groups, dim) flattens to rows cycling the groups
        self.groups = groups
        assert groups == 1 or not span_heads

        self.tensor_key = f"{self.key}.weight" if tensor_weight_suffix else f"{self.key}"
        # Source checkpoints that keep a grouped weight as one tensor per group: the rows are stacked at
        # load, and the module's own tensor is the stacked one
        self.alt_keys = alt_keys
        # Norm of the token embeddings in a model whose multimodal embeddings are not normalized: the rows of
        # multimodal embeddings (by params["input_ids"]) pass through as they are
        self.skip_mm_embeddings = skip_mm_embeddings

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        if not self.unweighted:
            stc = self.config.stc
            if self.alt_keys and not stc.has_tensor(self.tensor_key):
                weight = torch.stack([
                    stc.get_tensor(k, self.device, float2half = True, allow_bf16 = True, no_defer = True)
                    for k in self.alt_keys
                ]).half().contiguous()
            else:
                weight = stc.get_tensor(self.tensor_key, self.device, float2half = True, allow_bf16 = True)
            self._numel = weight.numel()
            self.weight = nn.Parameter(weight, requires_grad = False)
        else:
            self._numel = 0

    @override
    def unload(self):
        self.device = None
        self.weight = None

    @override
    def get_tensors(self):
        return {} if self.unweighted else {
            self.tensor_key: self.weight.data
        }

    def forward_torch(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim = -1, keepdim = True) + self.rms_norm_eps
        x = x * torch.rsqrt(var) * self.constant_scale
        x = x.to(dtype)
        if not self.unweighted:
            w = self.weight.view(self.groups, -1) if self.groups > 1 else self.weight
            x = x * w if self.constant_bias == 0.0 else x * (w + self.constant_bias)
        x = x.to(out_dtype or self.out_dtype)
        return x

    @override
    def weights_numel(self):
        return self._numel

    def can_fuse_residual(self, x: torch.Tensor, y: torch.Tensor) -> bool:
        """
        True if forward() can be called with residual_in = x for new sublayer output y
        (fused x += y; norm(x))
        """
        return (
            not self.span_heads and self.groups == 1 and
            x.dtype in (torch.half, torch.float) and
            y.dtype in (torch.half, torch.float) and
            x.is_contiguous() and y.is_contiguous() and
            x.shape[-1] % 4 == 0
        )

    def can_fuse_sandwich_post(self, x: torch.Tensor, y: torch.Tensor) -> bool:
        """True if this norm can serve as the post-norm half of a fused sandwich norm."""
        return (
            os.environ.get("EXL3_SANDWICH_NORM", "1") != "0" and
            not self.span_heads and self.groups == 1 and
            not self.skip_mm_embeddings and
            x.dtype in (torch.half, torch.float) and
            y.dtype in (torch.half, torch.float) and
            x.is_contiguous() and y.is_contiguous() and
            x.shape[-1] % 4 == 0
        )

    def can_fuse_sandwich(self, x: torch.Tensor, y: torch.Tensor, post_norm: RMSNorm, params: dict) -> bool:
        """True if post_norm(y) + residual_add(x) + self(x) can run as one fused kernel."""
        if not self.can_fuse_sandwich_post(x, y) or not post_norm.can_fuse_sandwich_post(x, y):
            return False
        if self.key in params.get("export_state_norm_keys", ()) or post_norm.key in params.get("export_state_norm_keys", ()):
            return False
        if self.weight is not None and post_norm.weight is not None and self.weight.dtype != post_norm.weight.dtype:
            return False
        return True

    def forward_sandwich(
        self,
        y_sub: torch.Tensor,
        residual: torch.Tensor,
        post_norm: RMSNorm,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        dtype = out_dtype or self.out_dtype or torch.half
        y_2d = y_sub.view(-1, y_sub.shape[-1])
        r_2d = residual.view(-1, residual.shape[-1])
        out_2d = torch.empty_like(y_2d, dtype = dtype)
        ext.rms_norm_sandwich(
            y_2d,
            post_norm.weight,
            self.weight,
            r_2d,
            out_2d,
            post_norm.rms_norm_eps,
            post_norm.constant_bias,
            post_norm.constant_scale,
            self.rms_norm_eps,
            self.constant_bias,
            self.constant_scale,
        )
        return out_2d.view(y_sub.shape)

    @override
    def forward(
        self,
        x: torch.Tensor,
        params,
        out_dtype: torch.dtype | None = None,
        residual: torch.Tensor | None = None,
        residual_in: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = out_dtype or self.out_dtype

        # Fused pre-norm residual: residual_in += x (in place), y = norm(residual_in)
        if residual_in is not None:
            x_2d = x.view(-1, x.shape[-1])
            r_2d = residual_in.view(-1, residual_in.shape[-1])
            y_2d = torch.empty_like(x_2d, dtype = dtype)
            ext.rms_norm_res_in(
                x_2d,
                self.weight,
                y_2d,
                r_2d,
                self.rms_norm_eps,
                self.constant_bias,
                self.constant_scale,
            )
            y = y_2d.view(x.shape)

        # ext.rms_norm expects row-major 2D inputs for the standard
        # per-channel RMSNorm path. Flattening keeps results consistent across
        # chunk/prefill shapes (e.g. [B, T, C] vs [B*T, C]).
        # TODO: Weight tensor is always contiguous, so this could be handled more efficiently in the extension
        elif not self.span_heads and x.dim() > 2:
            # Grouped norm: the flattened rows cycle the groups (input (..., groups, dim)), the
            # kernel selects the weight row by (row % groups)
            if self.groups > 1:
                assert x.shape[-2] == self.groups
            x_2d = x.reshape(-1, x.shape[-1]).contiguous()
            y_2d = torch.empty_like(x_2d, dtype = dtype) if residual is None else residual.view_as(x_2d)
            ext.rms_norm(
                x_2d,
                self.weight,
                y_2d,
                self.rms_norm_eps,
                self.constant_bias,
                self.constant_scale,
                self.span_heads,
                residual is not None,
                self.groups,
            )
            y = y_2d.view_as(x)
        else:
            assert self.groups == 1
            y = torch.empty_like(x, dtype = dtype) if residual is None else residual.view_as(x)
            ext.rms_norm(
                x,
                self.weight,
                y,
                self.rms_norm_eps,
                self.constant_bias,
                self.constant_scale,
                self.span_heads,
                residual is not None,
            )

        if self.skip_mm_embeddings and params.get("indexed_embeddings"):
            mm = params["input_ids"] >= FIRST_MM_EMBEDDING_INDEX
            if mm.any():
                mm = mm.to(y.device)
                y[mm] = x[mm].to(y.dtype)

        if self.key in params.get("export_state_norm_keys", ()):
            states = params.get("export_states")
            if states is None:
                states = params["export_states"] = []
            states.append(y.half())

        return y

    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        if self.unweighted:
            return []
        stc = self.config.stc
        storage = sum(stc.get_tensor_sizes(self.key))
        overhead = storage // 2 * (self.out_dtype or torch.half).itemsize
        tpa = TPAllocation(
            key = self.key,
            storage_per_device = storage,
            overhead_per_device = overhead,
        )
        return [tpa]

    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."
        return {
            "cls": RMSNorm,
            "kwargs": {
                "key": self.key,
                "rms_norm_eps": self.rms_norm_eps,
                "out_dtype": self.out_dtype,
                "constant_bias": self.constant_bias,
                "span_heads": self.span_heads,
                "constant_scale": self.constant_scale,
                "unweighted": self.unweighted,
                "groups": self.groups,
                "skip_mm_embeddings": self.skip_mm_embeddings,
            },
            "weight": producer.send(self.weight),
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        device = local_context["device"]
        module = RMSNorm(
            config = None,
            **exported["kwargs"],
        )
        module.device = device
        w = consumer.recv(exported["weight"], cuda = True)
        module.weight = nn.Parameter(w, requires_grad = False) if w is not None else None
        # span_heads is preserved via kwargs
        torch.cuda.synchronize()
        return module

    @staticmethod
    def tp_import_split(local_context, exported, plan, split):
        consumer = local_context["consumer"]
        device = local_context["device"]
        first, last = split
        module = RMSNorm(
            config = None,
            **exported["kwargs"],
        )
        module.device = device

        w = consumer.recv(exported["weight"], cuda = True)
        if w is not None:
            if w.dim() == 2:
                w = w[first : last, :]
            elif w.dim() == 1 and module.span_heads:
                # 1D weight tensor (e.g., span_heads=True norms)
                # split contains element indices
                w = w[first : last]
            module.weight = nn.Parameter(w.to(module.device).contiguous(), requires_grad = False)
        # span_heads is preserved via kwargs

        return module
