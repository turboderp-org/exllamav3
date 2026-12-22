from __future__ import annotations
from typing_extensions import override
import torch
from ..util.tensor import to2
from ..util.device_copy import to_device
from ..model.config import Config
from . import Module, RMSNorm, LayerNorm, Attention, GatedDeltaNet, GatedMLP, MLP, BlockSparseMLP, Linear
from .hyperconnections import HyperConnection, GatedResidual, hc_flush
from ..util import profile_opt

class TransformerBlock(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int | None = None,
        attn_norm: RMSNorm | LayerNorm | None = None,
        attn: Attention | GatedDeltaNet | None = None,
        attn_post_norm: RMSNorm | LayerNorm | None = None,
        mlp_norm: RMSNorm | LayerNorm | None = None,
        mlp: MLP | GatedMLP | BlockSparseMLP | None = None,
        mlp_post_norm: RMSNorm | LayerNorm | None = None,
        attn_hc: HyperConnection | None = None,
        mlp_hc: HyperConnection | None = None,
        alt_mlp_hc: Module | None = None,
        alt_mlp_norm: RMSNorm | LayerNorm | None = None,
        hc_enter: bool = False,
        hc_leave: bool = False,
        key_layer_scalar: str | None = None,
        key_attn_resid_scalar: str | None = None,
        key_mlp_resid_scalar: str | None = None,
        qmap: str | None = None,
        qbits_key: str = "bits",
        out_dtype: torch.dtype = None
    ):
        super().__init__(config, key, None)

        self.layer_idx = layer_idx
        self.attn_norm = attn_norm
        self.attn = attn
        self.attn_post_norm = attn_post_norm
        self.mlp_norm = mlp_norm
        self.mlp = mlp
        self.mlp_post_norm = mlp_post_norm
        self.attn_hc = attn_hc
        self.mlp_hc = mlp_hc
        self.alt_mlp_hc = alt_mlp_hc
        self.alt_mlp_norm = alt_mlp_norm
        self.hc_enter = hc_enter
        self.hc_leave = hc_leave
        self.qbits_key = qbits_key
        self.out_dtype = out_dtype

        self.key_layer_scalar = key_layer_scalar
        self.key_attn_resid_scalar = key_attn_resid_scalar
        self.key_mlp_resid_scalar = key_mlp_resid_scalar
        self.layer_scalar_t = None
        self.layer_scalar_f = None
        self.attn_resid_scalar = None
        self.mlp_resid_scalar = None

        # Hyperconnection sites (mHC): the block's residual is (bsz, seq, hc_mult, hidden)
        # fp32 streams, mixed at each sublayer site instead of the plain residual add
        if attn_hc is not None or mlp_hc is not None:
            assert (attn is None or attn_hc is not None) and (mlp is None or mlp_hc is not None), \
                "hyperconnections require attn_hc for attn and mlp_hc for mlp"
            assert all(v is None for v in (
                key_layer_scalar, key_attn_resid_scalar, key_mlp_resid_scalar,
            )), \
                "hyperconnections cannot combine with residual scalars"

        self.register_submodule(self.attn_hc)
        self.register_submodule(self.attn_norm)
        self.register_submodule(self.attn)
        self.register_submodule(self.attn_post_norm)
        self.register_submodule(self.alt_mlp_hc)
        self.register_submodule(self.alt_mlp_norm)
        self.register_submodule(self.mlp_hc)
        self.register_submodule(self.mlp_norm)
        self.register_submodule(self.mlp)
        self.register_submodule(self.mlp_post_norm)

        self.num_slices = mlp.num_slices if mlp else 1


    @override
    def optimizer_targets(self):
        a = self.attn.optimizer_targets() if self.attn else []
        m = self.mlp.optimizer_targets() if self.mlp else []
        return [a, m]

    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        if self.key_layer_scalar:
            self.layer_scalar_t = self.config.stc.get_tensor(
                self.key + "." + self.key_layer_scalar,
                None,
                allow_bf16 = True,
                no_defer = True,
            )
            assert self.layer_scalar_t.numel() == 1
            self.layer_scalar_f = self.layer_scalar_t.float().item()

        # TODO: Residual scalar tensors could be baked into preceding modules for models that use them
        #       (currently only Step3.7 vision tower)
        if self.key_attn_resid_scalar:
            self.attn_resid_scalar = self.config.stc.get_tensor(
                self.key + "." + self.key_attn_resid_scalar,
                device,
                allow_bf16 = True,
                no_defer = True,
            )
        if self.key_mlp_resid_scalar:
            self.mlp_resid_scalar = self.config.stc.get_tensor(
                self.key + "." + self.key_mlp_resid_scalar,
                device,
                allow_bf16 = True,
                no_defer = True,
            )

    def unload(self):
        super().unload()
        self.layer_scalar_t = None
        self.attn_resid_scalar = None
        self.mlp_resid_scalar = None

    def get_tensors(self):
        t = {}
        if self.key_layer_scalar is not None:
            t[self.key + "." + self.key_layer_scalar] = self.layer_scalar_t.data.contiguous()
        if self.key_attn_resid_scalar is not None:
            t[self.key + "." + self.key_attn_resid_scalar] = self.attn_resid_scalar.data.contiguous()
        if self.key_mlp_resid_scalar is not None:
            t[self.key + "." + self.key_mlp_resid_scalar] = self.mlp_resid_scalar.data.contiguous()
        return t

    def weights_numel(self):
        return (
            super().weights_numel() +
            (1 if self.key_layer_scalar is not None else 0) +
            (self.attn_resid_scalar.numel() if self.attn_resid_scalar is not None else 0) +
            (self.mlp_resid_scalar.numel() if self.mlp_resid_scalar is not None else 0)
        )

    @override
    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        # A deferred mHC apply_ (hyperconnections.hc_flush) lands before its streams move to another device
        if "hc_pending" in params and x.device != self.device:
            hc_flush(params)
        return super().prepare_for_device(x, params)

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:

        # Layers whose output state a drafter reads: layer indexes (the first instance), or (layer, instance)
        # pairs on models that run layers more than once
        export_state = params.get("export_state_layers")
        instance = params.get("layer_instance", 0)
        export_state = export_state and (
            (self.layer_idx in export_state and instance == 0) or (self.layer_idx, instance) in export_state
        )

        y_resid = None  # pending attn output whose residual add is folded into the MLP input norm
        y_resid_pn = None  # pending attn_post_norm for fused sandwich norm into mlp_norm
        y_resid_ar = None  # pending attn all_reduce contribution when fused with mlp_norm
        backend = params.get("backend")

        # Previous block's MLP output whose residual add (and optionally post-norm or TP all_reduce)
        # is folded into this block's input norm (forward_ls / mp_model_forward sets resid_defer when
        # the next module is a TransformerBlock on the same device)
        pending = params.pop("resid_pending", None)
        pending_pn = params.pop("resid_pending_post_norm", None)
        pending_ar = params.pop("resid_pending_ar", None)
        fuse_sandwich_in = (
            pending is not None and pending_pn is not None and pending_ar is None and
            self.attn is not None and not self.attn_hc and
            isinstance(self.attn_norm, RMSNorm) and self.attn_norm.can_fuse_sandwich(x, pending, pending_pn, params)
        )
        fuse_in = (
            pending is not None and pending_pn is None and self.attn is not None and not self.attn_hc and
            isinstance(self.attn_norm, RMSNorm) and self.attn_norm.can_fuse_residual(x, pending)
        )
        fuse_in_ar = (
            fuse_in and pending_ar is not None and
            getattr(backend, "direct_max_wire", 0) > 0 and backend.supports_fused_ar_rmsnorm(x) and
            not self.attn_norm.skip_mm_embeddings and
            self.attn_norm.key not in params.get("export_state_norm_keys", ()) and
            pending.shape == x.shape and backend.can_direct_all_reduce(pending)
        )
        if pending is not None and not fuse_in and not fuse_sandwich_in:
            if pending_ar is not None:
                backend.all_reduce(pending, pending_ar)
            if pending_pn is not None:
                pending_pn.forward(pending, params, residual = x)
            else:
                x += pending
        elif fuse_in and pending_ar is not None and not fuse_in_ar:
            backend.all_reduce(pending, pending_ar)

        if self.hc_enter:
            hc_mult = (self.attn_hc or self.mlp_hc).hc_mult
            x = x.float().unsqueeze(2).expand(-1, -1, hc_mult, -1).contiguous()

        if self.attn:
            if self.attn_hc:
                hc_post, hc_comb, y, normed = self.attn_hc.mix_norm(x, params, self.attn_norm)
                if self.attn_norm and not normed:
                    # Normalize from the collapse's own precision (fp32 on the carry path, see
                    # HyperConnection.mix_norm) rather than a half copy of it
                    y = self.attn_norm.forward(y, params, out_dtype = torch.half)
                elif not isinstance(y, tuple):
                    # (a tuple: one normed input per role, see AttnResidual.mix_norm)
                    y = y.half()
            elif fuse_in_ar:
                y = backend.all_reduce_resid_rmsnorm(pending, x, self.attn_norm, pending_ar, out_dtype = torch.half)
            elif fuse_sandwich_in:
                y = self.attn_norm.forward_sandwich(pending, x, pending_pn, params, out_dtype = torch.half)
            elif fuse_in:
                y = self.attn_norm.forward(pending, params, out_dtype = torch.half, residual_in = x)
            elif self.attn_norm:
                y = self.attn_norm.forward(x, params, out_dtype = torch.half)
            else:
                y = x.half()
            can_defer_attn_ar = (
                getattr(backend, "direct_max_wire", 0) > 0 and backend.supports_fused_ar_rmsnorm(x) and
                self.attn.tp_reduce and self.attn.tp_owner is None and
                self.attn.device == self.device and
                not self.attn_hc and self.attn_resid_scalar is None and self.attn_post_norm is None and
                not params.get("prefill") and
                self.mlp is not None and not self.mlp_hc and isinstance(self.mlp_norm, RMSNorm) and
                not self.mlp_norm.span_heads and self.mlp_norm.groups == 1 and
                not self.mlp_norm.skip_mm_embeddings and
                self.mlp_norm.key not in params.get("export_state_norm_keys", ())
            )
            if self.attn.device != self.device:
                # Attention pinned to the split's attention device (Model.load attn_device): its fp16
                # input and output are what crosses, the residual streams stay here
                y = self.attn.forward(self.attn.prepare_for_device(y, params), params)
                y = to_device(y, self.device)
            elif can_defer_attn_ar:
                backend.arm_defer_all_reduce(True)
                try:
                    y = self.attn.forward(y, params)
                finally:
                    backend.arm_defer_all_reduce(False)
                deferred_attn = backend.take_deferred_all_reduce()
                if deferred_attn is not None:
                    ar_t, ar_c = deferred_attn
                    if ar_t is y and y.shape == x.shape and self.mlp_norm.can_fuse_residual(x, y) and backend.can_direct_all_reduce(y):
                        y_resid = y
                        y_resid_ar = ar_c
                    else:
                        backend.all_reduce(ar_t, ar_c)
            else:
                y = self.attn.forward(y, params)
            if params.get("prefill") and not export_state:
                return x
            # Alternate pre-attention MLP input (e.g. NemoChonk Shortcut MoE: routed experts read
            # pre-attention state via params["residual"] while shared experts read post-attention x)
            alt_resid = None
            if self.alt_mlp_hc is not None or self.alt_mlp_norm is not None:
                r = self.alt_mlp_hc.forward(x, params) if self.alt_mlp_hc is not None else x
                alt_resid = (
                    self.alt_mlp_norm.forward(r, params, out_dtype = torch.half)
                    if self.alt_mlp_norm is not None else r.half()
                )
            if y_resid_ar is None:
                if self.attn_resid_scalar is not None:
                    y *= self.attn_resid_scalar
                if self.attn_hc:
                    if self.attn_post_norm:
                        # Sandwich norm: the sublayer output is normalized before it joins the streams
                        y = self.attn_post_norm.forward(y, params, out_dtype = torch.float)
                    x = self.attn_hc.apply_(x, y, hc_post, hc_comb, params)
                elif self.attn_post_norm:
                    if (
                        self.mlp is not None and not self.mlp_hc and
                        isinstance(self.attn_post_norm, RMSNorm) and isinstance(self.mlp_norm, RMSNorm) and
                        self.mlp_norm.can_fuse_sandwich(x, y, self.attn_post_norm, params)
                    ):
                        y_resid = y
                        y_resid_pn = self.attn_post_norm
                    else:
                        self.attn_post_norm.forward(y, params, residual = x)
                elif self.mlp is not None and self.mlp_norm is not None and self.mlp_norm.can_fuse_residual(x, y):
                    y_resid = y
                else:
                    x += y

        if self.mlp:
            if self.mlp_hc:
                hc_post, hc_comb, y, normed = self.mlp_hc.mix_norm(x, params, self.mlp_norm)
                if self.mlp_norm and not normed:
                    # Normalize from the collapse's own precision (fp32 on the carry path, see
                    # HyperConnection.mix_norm) rather than a half copy of it
                    y = self.mlp_norm.forward(y, params, out_dtype = torch.half)
                else:
                    y = y.half()
                if self.attn is not None and alt_resid is not None:
                    params["residual"] = alt_resid
            else:
                params["residual"] = alt_resid if (self.attn is not None and alt_resid is not None) else x
                if y_resid_ar is not None:
                    y = backend.all_reduce_resid_rmsnorm(y_resid, x, self.mlp_norm, y_resid_ar, out_dtype = torch.half)
                elif y_resid is not None and y_resid_pn is not None:
                    y = self.mlp_norm.forward_sandwich(y_resid, x, y_resid_pn, params, out_dtype = torch.half)
                elif y_resid is not None:
                    y = self.mlp_norm.forward(y_resid, params, out_dtype = torch.half, residual_in = x)
                elif self.mlp_norm:
                    y = self.mlp_norm.forward(x, params, out_dtype = torch.half)
                else:
                    y = x.half()
            can_defer_mlp_ar = (
                getattr(backend, "direct_max_wire", 0) > 0 and backend.supports_fused_ar_rmsnorm(x) and
                self.mlp.tp_reduce and self.mlp.tp_owner is None and
                not self.mlp_hc and self.mlp_resid_scalar is None and self.mlp_post_norm is None and
                getattr(self.mlp, "routed_post_norm", None) is None and
                getattr(self.mlp, "shared_experts_post_norm", None) is None and
                params.get("resid_defer") and "forward" not in self.__dict__ and
                not export_state and self.layer_scalar_f is None and
                (out_dtype or self.out_dtype) in (None, x.dtype)
            )
            deferred_mlp = None
            if can_defer_mlp_ar:
                backend.arm_defer_all_reduce(True)
                try:
                    y = self.mlp.forward(y, params)
                finally:
                    backend.arm_defer_all_reduce(False)
                deferred_mlp = backend.take_deferred_all_reduce()
            else:
                y = self.mlp.forward(y, params)
            if deferred_mlp is not None:
                ar_t, ar_c = deferred_mlp
                if ar_t is y and y.shape == x.shape and backend.can_direct_all_reduce(y):
                    params["resid_pending"] = y
                    params["resid_pending_ar"] = ar_c
                    return x
                backend.all_reduce(ar_t, ar_c)
            if self.mlp_resid_scalar is not None:
                y *= self.mlp_resid_scalar
            if self.mlp_hc:
                if self.mlp_post_norm:
                    y = self.mlp_post_norm.forward(y, params, out_dtype = torch.float)
                x = self.mlp_hc.apply_(x, y, hc_post, hc_comb, params)
            elif self.mlp_post_norm:
                if (
                    params.get("resid_defer") and "forward" not in self.__dict__ and
                    not export_state and self.layer_scalar_f is None and
                    (out_dtype or self.out_dtype) in (None, x.dtype) and
                    isinstance(self.mlp_post_norm, RMSNorm) and
                    self.mlp_post_norm.can_fuse_sandwich_post(x, y)
                ):
                    params["resid_pending"] = y
                    params["resid_pending_post_norm"] = self.mlp_post_norm
                    return x
                self.mlp_post_norm.forward(y, params, residual = x)
            elif (
                params.get("resid_defer") and "forward" not in self.__dict__ and
                not export_state and self.layer_scalar_f is None and
                (out_dtype or self.out_dtype) in (None, x.dtype)
            ):
                params["resid_pending"] = y
                return x
            else:
                x += y

        if self.hc_leave:
            hc_flush(params)
            x = x.mean(dim = 2)

        tail_hc = self.mlp_hc or self.attn_hc
        if (
            export_state
            and isinstance(tail_hc, GatedResidual)
            and tail_hc.next_site is not None
            and not params.get("prefill")
        ):
            # GatedResidual models (Qwen4) carry a multi-stream residual stack and collapse it
            # into a single hidden state at the next site's mix; defer capture to that successor
            # so drafters (DFlash2) receive the collapsed 1-stream state rather than stream mean
            params["_gr_export_next"] = tail_hc.next_site
            export_state = False

        if export_state:
            hc_flush(params)
            s = params.get("export_states")
            if s is None:
                s = params["export_states"] = []
            # With hyperconnections the residual is a stream stack; export the stream mean as
            # the collapsed hidden state (streams start as broadcast copies of the embedding),
            # unless the connection names the state itself
            if not self.attn_hc or self.hc_leave:
                x_ = x
            elif hasattr(self.attn_hc, "export_state"):
                x_ = self.attn_hc.export_state(x)
            else:
                x_ = x.mean(dim = 2)
            if x_.dtype == torch.half:
                s.append(x_.clamp_(-65504.0, 65504.0))
            else:
                x_ = x_.half()
                x_.clamp_(-65504.0, 65504.0)
                s.append(x_)

        if self.layer_scalar_f is not None:
            hc_flush(params)
            x *= self.layer_scalar_f

        # A monkey-patched Module.forward (steering, activation capture) expects the returned
        # tensor to carry this block's completed residual, not an unapplied params["hc_pending"]
        if "forward" in self.__dict__ and "hc_pending" in params:
            hc_flush(params)

        return to2(x, out_dtype, self.out_dtype)


    def get_name(self):
        name = super().get_name()
        if not self.attn and not self.mlp:
            name += " (no-op)"
        return name


    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."

        def _export(child):
            nonlocal producer
            return child.tp_export(plan, producer) if child is not None else None

        return {
            "cls": TransformerBlock,
            "kwargs": {
                "key": self.key,
                "layer_idx": self.layer_idx,
                "out_dtype": self.out_dtype,
                "hc_enter": self.hc_enter,
                "hc_leave": self.hc_leave,
                "key_layer_scalar": self.key_layer_scalar,
                "key_attn_resid_scalar": self.key_attn_resid_scalar,
                "key_mlp_resid_scalar": self.key_mlp_resid_scalar,
            },
            **{name: _export(getattr(self, name, None)) for name in (
                "attn_hc",
                "attn_norm",
                "attn",
                "attn_post_norm",
                "alt_mlp_hc",
                "alt_mlp_norm",
                "mlp_hc",
                "mlp_norm",
                "mlp",
                "mlp_post_norm",
            )},
            # Per-layer scalars load from the tensor collection, which TP children don't have
            "layer_scalar_f": self.layer_scalar_f,
            "attn_resid_scalar": producer.send(self.attn_resid_scalar),
            "mlp_resid_scalar": producer.send(self.mlp_resid_scalar),
            "device": self.device,
        }


    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        device = local_context["device"]

        def _import(name):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import(local_context, exported[name], plan) \
                if exported.get(name) else None

        module = TransformerBlock(
            config = None,
            **exported["kwargs"],
            attn_hc = _import("attn_hc"),
            attn_norm = _import("attn_norm"),
            attn = _import("attn"),
            attn_post_norm = _import("attn_post_norm"),
            alt_mlp_hc = _import("alt_mlp_hc"),
            alt_mlp_norm = _import("alt_mlp_norm"),
            mlp_hc = _import("mlp_hc"),
            mlp_norm = _import("mlp_norm"),
            mlp = _import("mlp"),
            mlp_post_norm = _import("mlp_post_norm"),
        )

        module.layer_scalar_f = exported.get("layer_scalar_f")
        module.attn_resid_scalar = consumer.recv(exported.get("attn_resid_scalar"), cuda = True)
        module.mlp_resid_scalar = consumer.recv(exported.get("mlp_resid_scalar"), cuda = True)
        module.device = device
        return module


class ParallelDecoderBlock(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int | None = None,
        input_norm: RMSNorm | LayerNorm | None = None,
        attn: Attention | None = None,
        mlp: MLP | GatedMLP | None = None,
        qmap: str | None = None,
        qbits_key: str = "bits",
        out_dtype: torch.dtype = None
    ):
        super().__init__(config, key, None)

        self.layer_idx = layer_idx
        self.input_norm = input_norm
        self.attn = attn
        self.mlp = mlp
        self.qbits_key = qbits_key
        self.out_dtype = out_dtype

        self.register_submodule(self.input_norm)
        self.register_submodule(self.attn)
        self.register_submodule(self.mlp)

        self.num_slices = mlp.num_slices if mlp else 1

        self.tp_reduce = False


    @override
    def optimizer_targets(self):
        a = self.attn.optimizer_targets() if self.attn else []
        m = self.mlp.optimizer_targets() if self.mlp else []
        return [a, m]


    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:

        y = self.input_norm.forward(x, params, out_dtype = torch.half)
        y1 = self.attn.forward(y, params)
        if not params.get("prefill"):
            y2 = self.mlp.forward(y, params)
            y1 += y2

            if self.tp_reduce:
                self.tp_collect(params["backend"], y1)

            x += y1

        return to2(x, out_dtype, self.out_dtype)


    def get_name(self):
        name = super().get_name()
        if not self.attn and not self.mlp:
            name += " (no-op)"
        return name


    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."

        def _export(child):
            nonlocal producer
            return child.tp_export(plan, producer) if child is not None else None

        return {
            "cls": ParallelDecoderBlock,
            "kwargs": {
                "key": self.key,
                "layer_idx": self.layer_idx,
                "out_dtype": self.out_dtype,
            },
            **{name: _export(getattr(self, name, None)) for name in (
                "input_norm",
                "attn",
                "mlp",
            )},
            "device": self.device,
        }


    @staticmethod
    def tp_import(local_context, exported, plan):
        device = local_context["device"]

        def _import(name, **kwargs):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import(local_context, exported[name], plan, **kwargs) \
                if exported.get(name) else None

        module = ParallelDecoderBlock(
            config = None,
            **exported["kwargs"],
            input_norm = _import("input_norm"),
            attn = _import("attn", skip_reduction = True),
            mlp = _import("mlp", skip_reduction = True),
        )
        module.device = device

        # Use single reduction for sum of mlp and attn
        module.tp_reduce = True
        module.tp_owner = module.tp_single_owner(
            local_context, exported["attn"]["kwargs"]["key"], exported["mlp"]["kwargs"]["key"])
        return module
