from __future__ import annotations
from typing_extensions import override
import torch
from .. import LayerNorm
from ...model.config import Config
from ...model.model_tp_fn import mp_model_forward_embedding
from ...modules import Module, Linear, RMSNorm
from ...util.rope import RopeSettings, RoPE
from ...util.tensor import get_for_device, to2

class DFlashInputLayer(Module):

    # Class-level so it also exists on instances built without __init__ (tests)
    mask_embedding = None
    # Leading modules of the target that make its input embedding: the table, plus the embedding norm on
    # targets that normalize it (Inkling2; set by the drafter's attach_to)
    embed_modules = 1

    def __init__(
        self,
        config: Config,
        key: str,
        key_norm: str,
        hidden_size: int,
        target_state_size: int,
        mask_token_id: int,
        rms_norm_eps: float,
        native_draft_len: int,
        out_dtype: torch.dtype | None = torch.float,
        qmap: str | None = None,
        key_aux_norms: str | None = None,
        num_aux_norms: int = 0,
        input_embedding_scale: float = 1.0,
        key_mask_embedding: str | None = None,
    ):
        super().__init__(config, key, None)
        self.module_name = "DFlashInputLayer"
        self.qmap = qmap
        self.key = key
        self.hidden_size = hidden_size
        self.target_state_size = target_state_size
        self.out_dtype = out_dtype
        self.native_draft_len = native_draft_len

        self.proj = Linear(
            config = config,
            key = f"{key}",
            in_features = self.target_state_size,
            out_features = self.hidden_size,
            qmap = (qmap + ".input") if qmap else None,
            out_dtype = out_dtype,
            pad_to = 1
        )

        self.norm = RMSNorm(
            config = config,
            key = f"{key_norm}",
            rms_norm_eps = rms_norm_eps,
            out_dtype = out_dtype,
        )

        self.register_submodule(self.proj)
        self.register_submodule(self.norm)

        # Per-tap norms (Laguna DFlash): each captured target hidden state is RMS-normed
        # individually before the taps are concatenated and projected by fc
        self.aux_norms = []
        if key_aux_norms is not None:
            for i in range(num_aux_norms):
                aux_norm = RMSNorm(
                    config = config,
                    key = f"{key_aux_norms}.{i}",
                    rms_norm_eps = rms_norm_eps,
                    out_dtype = torch.half,
                )
                self.aux_norms.append(aux_norm)
                self.register_submodule(aux_norm)

        self.mask_token_id = mask_token_id
        self.input_embedding_scale = input_embedding_scale

        # Optional learned vector for the mask positions, for drafters whose mask_token_id has no
        # trained row in the target's embedding table
        self.key_mask_embedding = key_mask_embedding

        # Populated by attach_to()
        self.attached_model = None

        self.caps.update({"x_cpu": True})


    def optimizer_targets(self):
        raise NotImplementedError()


    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        if self.key_mask_embedding:
            self.mask_embedding = self.config.stc.get_tensor(
                self.key_mask_embedding, device, allow_bf16 = True, no_defer = True
            ).view(-1)


    @override
    def unload(self):
        self.mask_embedding = None
        super().unload()


    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        return x


    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ):
        bsz, seqlen = x.shape
        noise_mask = torch.full((bsz, self.native_draft_len - 1), self.mask_token_id, dtype = torch.long)
        x = torch.cat((x, noise_mask), dim = -1)
        attached = self.attached_model()
        if not attached.loaded_tp and self.embed_modules == 1:
            x = attached.modules[0].forward(x, params)
        elif not attached.loaded_tp:
            # Table and norm may sit on different devices (autosplit); each takes its input over, with params of
            # its own, as the target's forward and the Inkling2 drafter's input do
            p = {}
            for m in attached.modules[:self.embed_modules]:
                x = m.forward(m.prepare_for_device(x, p), p)
        else:
            emb_mod = attached.tp_output_rank_modules()[0]
            x = emb_mod.forward(emb_mod.prepare_for_device(x, params), params)
        if self.input_embedding_scale != 1.0:
            x = x * self.input_embedding_scale
        if self.mask_embedding is not None:
            # The trailing native_draft_len - 1 positions are the mask tokens
            x[:, -(self.native_draft_len - 1):, :] = self.mask_embedding.to(x.dtype)
        return x
