from __future__ import annotations
from typing_extensions import override
import torch
import torch.nn.functional as F
from .. import Module, Linear
from ...model import Config
from ...util.tensor import get_for_device, to2


class Inkling2VisionEmbedder(Module):
    """
    Linear patch embedding plus the learned position table resampled to the image's patch grid, with the
    class token in front. The resampling indices and weights are computed on the host per image
    (params "bilinear_indices", "bilinear_weights")
    """

    def __init__(
        self,
        config: Config,
        key: str,
        hidden_size: int,
        patch_dim: int,
        out_dtype: torch.dtype = torch.float,
    ):
        super().__init__(config, key, None)
        self.module_name = "Inkling2VisionEmbedder"
        self.hidden_size = hidden_size
        self.out_dtype = out_dtype
        self.raw_keys = [f"{key}.{n}" for n in ("position_embedding", "class_embedding", "cls_position_embedding")]
        self.raw = None

        self.patch_embedding = Linear(
            config = config,
            key = f"{key}.patch_embedding",
            in_features = patch_dim,
            out_features = hidden_size,
            qmap = None,
            out_dtype = torch.half,
            pad_to = 1,
        )
        self.register_submodule(self.patch_embedding)


    @override
    def optimizer_targets(self):
        return []


    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        self.raw = [stc.get_tensor(k, device, float2half = True, allow_bf16 = True, no_defer = True) for k in self.raw_keys]


    @override
    def unload(self):
        super().unload()
        self.raw = None


    @override
    def weights_numel(self):
        return super().weights_numel() + sum(t.numel() for t in self.raw or [])


    @override
    def get_tensors(self):
        # The Linear submodule exports itself
        if self.raw is None:
            return {}
        return {k: t.contiguous() for k, t in zip(self.raw_keys, self.raw)}


    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        table, cls, cls_pos = self.raw
        y = self.patch_embedding.forward(x.half(), params, out_dtype = torch.half).float()
        indices = get_for_device(params, "bilinear_indices", self.device)
        weights = get_for_device(params, "bilinear_weights", self.device)
        # One corner at a time: gathering all four at once takes 4x the fp32 scratch
        pos_emb = table[indices[0]].float() * weights[0][:, None]
        for c in range(1, indices.shape[0]):
            pos_emb += table[indices[c]].float() * weights[c][:, None]
        y += pos_emb.unsqueeze(0)
        head = (cls.float() + cls_pos.float()).view(1, 1, -1).expand(y.shape[0], 1, -1)
        y = torch.cat((head, y), dim = 1)
        return to2(y, out_dtype, self.out_dtype)


class Inkling2VisionAdapter(Module):
    """
    Drops the class token, concatenates each (merge_size x merge_size) square of patch states into one row
    (patch-major: the square's patches in raster order, one after the other) and applies the first
    projection and its GELU. The second projection is a module of its own, as the two have separate keys.
    The tower's sequence is the class token and then the patches in raster order (params "vision_grid": the
    image's rows and columns after the merge)
    """

    def __init__(
        self,
        config: Config,
        key: str,
        in_size: int,
        out_size: int,
        merge_size: int,
        out_dtype: torch.dtype = torch.half,
        qmap: str | None = None,
    ):
        super().__init__(config, key, None)
        self.module_name = "Inkling2VisionAdapter"
        self.merge_size = merge_size
        self.out_dtype = out_dtype

        self.proj = Linear(
            config = config,
            key = key,
            in_features = in_size,
            out_features = out_size,
            qmap = qmap,
            out_dtype = torch.half,
            pad_to = 1,
        )
        self.register_submodule(self.proj)


    @override
    def optimizer_targets(self):
        return []


    @override
    def weights_numel(self):
        return self.proj.weights_numel()


    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        bsz, _, dim = x.shape
        m = self.merge_size
        rows, cols = params["vision_grid"]
        x = x[:, 1:].view(bsz, rows, m, cols, m, dim).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(bsz, rows * cols, m * m * dim)
        y = self.proj.forward(x.half(), params)
        y = F.gelu(y)
        return to2(y, out_dtype, self.out_dtype)
