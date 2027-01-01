from __future__ import annotations
from typing_extensions import override
import os
import torch
import torch.nn.functional as F
from torch import nn
from ..model.config import Config
from ..util.tensor import to2
from . import Module, Linear
from .linear import has_runtime_lora, lora_graphed, lora_epoch
from ..ext import exllamav3_ext as ext
from ..constants import MAX_MLP_INTERMEDIATE
from ..model.model_tp_alloc import TPAllocation
from .multilinear import MultiLinear
from .quant.exl3 import LinearEXL3
from ..util.backend import DECODE_MAX_BSZ
from ..util.tensor import g_tensor_cache

_FUSED_INT8_ACT_IDS = {"silu": 0, "gelu": 1, "relu2": 2}

# Prefill internal sub-chunk size (tokens across batch) for bounding intermediate gate/up/act
# scratch in MLP / GatedMLP on large chunks; 0 disables
_mlp_sub_chunk = int(os.environ.get("EXL3_PREFILL_SUB_CHUNK", "4096"))

# Rows the statics of the one-call decode paths are sized for (BC_GatedMLP, BC_BlockSparseMLP). Has to match
# MAX_BSZN in exllamav3_ext/libtorch/mlp.h on every backend. Which batches take those paths is a separate,
# per-backend choice: DECODE_MAX_BSZ
MAX_BSZN = 32


def gated_act_slopes(activation_fn: str, g: torch.Tensor, u: torch.Tensor, act_limit: float, act_limit2: float = 0.0):
    """
    Slopes of the gated activation a = act(g) * u with respect to u and to g, elementwise in fp32, following
    the activation kernels including their clamps. Returns (da/du, da/dg), or None for an activation without
    a closed form here.
    """
    g = g.float()
    u = u.float()

    if activation_fn == "swiglu_softcap":
        # softcap(g, c_g) * sigmoid(g) * softcap(u, c_u), softcap(x, c) = c * tanh(x / c)
        tg, tu = torch.tanh(g / act_limit), torch.tanh(u / act_limit2)
        sg = torch.sigmoid(g)
        du = act_limit * tg * sg * (1.0 - tu * tu)
        dg = ((1.0 - tg * tg) * sg + act_limit * tg * sg * (1.0 - sg)) * act_limit2 * tu
        return du, dg

    if activation_fn == "swiglu_oai":
        free_g = free_u = None
        if act_limit:
            free_g, free_u = g < act_limit, u.abs() < act_limit
            g = g.clamp(max = act_limit)
            u = u.clamp(-act_limit, act_limit)
        sg = torch.sigmoid(1.702 * g)
        du = g * sg
        dg = sg * (1.0 + 1.702 * g * (1.0 - sg)) * (u + 1.0)
        if act_limit:
            du = du * free_u
            dg = dg * free_g
        return du, dg

    match activation_fn:
        case "silu":
            sg = torch.sigmoid(g)
            f = g * sg
            df = sg * (1.0 + g * (1.0 - sg))
        case "gelu":
            t = torch.tanh(0.7978845608028654 * (g + 0.044715 * g ** 3))
            f = 0.5 * g * (1.0 + t)
            df = 0.5 * (1.0 + t) + 0.5 * g * (1.0 - t * t) * 0.7978845608028654 * (1.0 + 0.134145 * g * g)
        case "relu2":
            r = F.relu(g)
            f = r * r
            df = 2.0 * r
        case _:
            return None

    if act_limit:
        du = f.clamp(max = act_limit) * (u.abs() < act_limit)
        dg = df * u.clamp(-act_limit, act_limit) * (f < act_limit)
    else:
        du = f
        dg = df * u
    return du, dg


def capture_out_sensitivity(
    capture: dict,
    gate: Linear,
    up: Linear,
    down: Linear,
    g: torch.Tensor,
    u: torch.Tensor,
    activation_fn: str,
    act_limit: float,
    weights: torch.Tensor | None = None,
    act_limit2: float = 0.0,
):
    """
    Accumulate, per intermediate channel of a gated MLP, how strongly the MLP's output responds to an error in
    the gate and up projections' outputs: the mean square slope of act(g) * u along each of the two, to be
    multiplied by the energy of the channel's down projection row (see finalize_out_sensitivity). This is the
    part of the downstream sensitivity that is local to the MLP; it decides whether the converter applies
    output channel scales to the two projections (regularize() in quant/exl3_lib/quantize.py).

    :param capture:
        dict of accumulators, keyed by Linear key (params["capture_sens"] during calibration)

    :param g, u:
        outputs of the gate and up projections, shape (..., intermediate)

    :param weights:
        optional weight per row (routing weights of a block-sparse MLP)
    """
    n = g.shape[-1]
    slopes = gated_act_slopes(activation_fn, g.reshape(-1, n), u.reshape(-1, n), act_limit, act_limit2)
    if slopes is None:
        return
    rows = g.numel() // n
    dn = None
    for linear, c in zip((up, gate), slopes):
        if linear is None or linear.qmap is None:
            continue
        if weights is not None:
            c = c * weights.float().view(-1, 1)
        c = torch.nan_to_num(c, nan = 0.0, posinf = 0.0, neginf = 0.0)
        acc = capture.get(linear.key)
        if acc is None:
            if dn is None:
                dn = down.inner.get_weight_tensor()[:n].float().square().sum(dim = 1).double()
            acc = capture[linear.key] = {
                "sum": torch.zeros(n, dtype = torch.double, device = g.device),
                "count": 0,
                "down": dn.to(g.device),
            }
        acc["sum"] += c.double().square().sum(dim = 0)
        acc["count"] += rows


def capture_out_sensitivity_batched(
    capture: dict,
    gates: list,
    ups: list,
    downs: list,
    g: torch.Tensor,
    u: torch.Tensor,
    expert_ids: torch.Tensor,
    counts: list[int],
    activation_fn: str,
    act_limit: float,
    weights: torch.Tensor,
    act_limit2: float = 0.0,
):
    """
    Batched equivalent of capture_out_sensitivity over only the routed rows of a group of experts:
    g, u: (total_routed, n) concatenated routed outputs; expert_ids: (total_routed,) local slot
    index in [0, len(gates)); counts: number of routed rows per slot; weights: (total_routed,)
    routing weights. Runs gated_act_slopes once over only the routed rows and reduces per expert
    with index_add_, preserving exact counts, accumulator schema, and never-routed omissions.
    """
    if g.numel() == 0:
        return
    n = g.shape[-1]
    slopes = gated_act_slopes(activation_fn, g.reshape(-1, n), u.reshape(-1, n), act_limit, act_limit2)
    if slopes is None:
        return
    num_e = len(gates)
    w = weights.float().view(-1, 1)
    dn_cache = {}
    for linears, c in zip((ups, gates), slopes):
        active = [(j, linears[j], counts[j]) for j in range(num_e)
                  if counts[j] > 0 and linears[j] is not None and linears[j].qmap is not None]
        if not active:
            continue
        c = torch.nan_to_num(c * w, nan = 0.0, posinf = 0.0, neginf = 0.0)
        sums = torch.zeros((num_e, n), dtype = torch.double, device = g.device)
        sums.index_add_(0, expert_ids, c.double().square())
        dst_list = []
        src_list = []
        for j, linear, cnt in active:
            acc = capture.get(linear.key)
            if acc is None:
                dn = dn_cache.get(j)
                if dn is None:
                    dn = dn_cache[j] = downs[j].inner.get_weight_tensor()[:n].float().square().sum(dim = 1).double().to(g.device)
                acc = capture[linear.key] = {
                    "sum": torch.zeros(n, dtype = torch.double, device = g.device),
                    "count": 0,
                    "down": dn,
                }
            dst_list.append(acc["sum"])
            src_list.append(sums[j])
            acc["count"] += cnt
        torch._foreach_add_(dst_list, src_list)


def merge_out_sensitivity(capture: dict, other: dict):
    """Fold the accumulators of another device's calibration shard into capture"""
    for key, acc in other.items():
        if key not in capture:
            capture[key] = acc
        else:
            m = capture[key]
            m["sum"] += acc["sum"].to(m["sum"].device)
            m["count"] += acc["count"]


def finalize_out_sensitivity(capture: dict) -> dict:
    """Per-channel output sensitivity for every captured Linear, keyed by Linear key, on the CPU"""
    return {
        key: (acc["sum"] / max(acc["count"], 1) * acc["down"]).float().cpu()
        for key, acc in capture.items()
    }

class MLP(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        hidden_size: int,
        intermediate_size: int,
        out_size: int | None = None,
        key_up: str | None = None,
        key_down: str | None = None,
        key_alpha_p: str | None = None,
        key_alpha_n: str | None = None,
        alpha_p: float | None = None,
        alpha_n: float | None = None,
        qmap: str | None = None,
        out_dtype: torch.dtype = None,
        activation_fn: str = "silu",
        act_limit: float = 0.0,
        intermediate_split_size: int | None = MAX_MLP_INTERMEDIATE,
        interm_dtype: torch.dtype = None,
        pad_to = 128,
        ups: list[Linear | Module] = None,
        downs: list[Linear | Module] = None,
        select_hq_bits: int = 0,
        qbits_key: str = "bits"
    ):
        super().__init__(config, key, None)

        self.q_priority = 1 + select_hq_bits
        self.hidden_size = hidden_size
        self.pad_to = pad_to
        self.out_dtype = out_dtype
        self.interm_dtype = interm_dtype
        self.activation_fn = activation_fn
        self.act_limit = act_limit
        self.intermediate_size = intermediate_size
        self.intermediate_split_size = intermediate_split_size
        self.out_size = out_size or hidden_size

        fkey, frange_up = None, None

        if ups is not None:
            assert downs is not None and len(downs) == len(ups)
            self.num_slices = len(ups)
            self.ups = ups
            self.downs = downs

        else:
            if intermediate_split_size and intermediate_size > intermediate_split_size:
                num_slices = (intermediate_size + intermediate_split_size - 1) // intermediate_split_size
                interm_slice = intermediate_size // num_slices // 128 * 128
                interm_split = [interm_slice for _ in range(num_slices)]
                interm_split[-1] += intermediate_size - sum(interm_split)
                self.num_slices = num_slices
            else:
                interm_split = [intermediate_size]
                self.num_slices = 1

            self.ups = []
            self.downs = []

            a = 0
            for idx, sp in enumerate(interm_split):
                b = a + sp

                if self.num_slices > 1:
                    s_key_u = f"{key}.{key_up}.slice.{idx}"
                    s_key_d = f"{key}.{key_down}.slice.{idx}"
                    a_key_u = f"{key}.{key_up}"
                    a_key_d = f"{key}.{key_down}"
                else:
                    s_key_u = f"{key}.{key_up}"
                    s_key_d = f"{key}.{key_down}"
                    a_key_u = None
                    a_key_d = None

                up = Linear(
                    config = config,
                    key = s_key_u,
                    in_features = hidden_size,
                    out_features = b - a,
                    full_in_features = hidden_size,
                    full_out_features = intermediate_size,
                    first_in_feature = 0,
                    first_out_feature = a,
                    qmap = qmap + ".input" if qmap is not None else None,
                    fkey = fkey,
                    frange = frange_up,
                    alt_key = a_key_u,
                    out_dtype = self.interm_dtype,
                    pad_to = pad_to,
                    select_hq_bits = select_hq_bits,
                    qgroup = key + ".u",
                    qbits_key = qbits_key,
                )
                down = Linear(
                    config = config,
                    key = s_key_d,
                    in_features = b - a,
                    out_features = self.out_size,
                    full_in_features = intermediate_size,
                    full_out_features = self.out_size,
                    first_in_feature = a,
                    first_out_feature = 0,
                    qmap = qmap + ".down" if qmap is not None else None,
                    alt_key = a_key_d,
                    out_dtype = self.out_dtype,
                    allow_input_padding = True,
                    pad_to = pad_to,
                    trim_padded_out = True,
                    select_hq_bits = select_hq_bits,
                    qgroup = key + ".d",
                    qbits_key = qbits_key,
                )

                self.ups.append(up)
                self.downs.append(down)

                self.register_submodule(up)
                self.register_submodule(down)

                a = b

        self.activation_fn = activation_fn
        self.key_alpha_p = key_alpha_p
        self.key_alpha_n = key_alpha_n
        self.alpha_p = alpha_p
        self.alpha_n = alpha_n

        match activation_fn:
            case "silu": self.activation_fn_call = F.silu
            case "gelu": self.activation_fn_call = lambda x: F.gelu(x, approximate = "tanh")
            case "gelu_exact": self.activation_fn_call = F.gelu
            case "quick_gelu": self.activation_fn_call = lambda x: x * torch.sigmoid(1.702 * x)
            case "relu2": self.activation_fn_call = lambda x: torch.square(F.relu(x))
            case "clamped_relu2":
                c = float(act_limit) if act_limit else 16.0
                def clamped_relu2(x, _c = c):
                    if (
                        _c > 0.0
                        and x.is_cuda
                        and x.dtype in (torch.half, torch.float)
                        and x.is_contiguous()
                        and (x.numel() & 1) == 0
                        and (x.data_ptr() % (2 * x.element_size())) == 0
                    ):
                        a = x if x.dtype == torch.half else torch.empty_like(x, dtype = torch.half)
                        ext.clamped_relu2_mul(x, x, a, _c)
                        return a
                    return torch.square(F.relu(_c * torch.tanh(x.float() / _c))).to(x.dtype)
                self.activation_fn_call = clamped_relu2
            case "xielu": self.activation_fn_call = self.act_xielu

        self.tp_reduce = False

        self.bc = None
        self.bsz1_pa_args = []
        # Runtime LoRA routing, refreshed when an adapter is attached or detached
        self._lora_epoch = -1
        self._lora_bc = True


    @override
    def optimizer_targets(self):
        u, d = [], []
        for m in self.ups: u += m.optimizer_targets()
        for m in self.downs: d += m.optimizer_targets()
        return [[u, d]]


    @override
    def can_defer_load(self):
        if self.num_slices > 1: return False
        return super().can_defer_load()


    @override
    def load(self, device: torch.Device, load_slice: int | None = None, **kwargs):
        if load_slice is None:
            super().load(device, **kwargs)
        else:
            self.ups[load_slice].load(device, **kwargs)
            self.downs[load_slice].load(device, **kwargs)
        if self.key_alpha_p:
            self.alpha_p = self.config.stc.get_tensor(self.key_alpha_p, None, optional = False, allow_bf16 = True)
        if self.key_alpha_n:
            self.alpha_n = self.config.stc.get_tensor(self.key_alpha_n, None, optional = False, allow_bf16 = True)
        self.load_local(device, **kwargs)


    def load_local(self, device: torch.Device, **kwargs):
        # Graphed bsz-1 path (up -> act -> down in one C++ call)
        self.bc = None
        if (
            device != torch.device("cpu") and
            self.num_slices == 1 and
            self.activation_fn in ("silu", "gelu", "relu2", "clamped_relu2") and
            self.interm_dtype in (None, torch.half) and
            self.ups[0].quant_type == "exl3" and self.ups[0].inner.bc is not None and
            self.downs[0].quant_type == "exl3" and self.downs[0].inner.bc is not None
        ):
            up0, down0 = self.ups[0], self.downs[0]
            self.bsz1_pa_args = [
                (device, (1, 1, up0.out_features), torch.half, "mlp_u"),
                (device, (1, 1, up0.out_features), torch.half, "mlp_ones"),
            ]
            u, ones = (g_tensor_cache.get(*arg) for arg in self.bsz1_pa_args)
            ones.fill_(1.0)

            # Zero-padded staging statics for padded projection dims (hidden % 128 != 0)
            xp = None
            if up0.in_features != self.hidden_size:
                xp = g_tensor_cache.get(device, (1, up0.in_features), torch.half, "mlp_xp")
                xp.zero_()
            yp = None
            if down0.out_features != self.out_size:
                yp = g_tensor_cache.get(device, (1, down0.out_features), self.out_dtype or torch.half, "mlp_yp")

            bc_act_limit = (float(self.act_limit) if self.act_limit else 16.0) if self.activation_fn == "clamped_relu2" else 0.0
            self.bc = ext.BC_MLP(
                xp = xp,
                u = u,
                ones = ones,
                yp = yp,
                act_silu = self.activation_fn == "silu",
                act_gelu = self.activation_fn == "gelu",
                act_relu2 = self.activation_fn == "relu2",
                up = up0.inner.bc,
                down = down0.inner.bc,
                act_limit = bc_act_limit,
                hidden_size = self.hidden_size,
                out_size = self.out_size,
                act_clamped_relu2 = self.activation_fn == "clamped_relu2",
            )


    @override
    def unload(self):
        super().unload()
        self.alpha_p = None
        self.alpha_n = None
        self.bc = None
        self.bsz1_pa_args = []


    @override
    def pin_linears(self):
        # Pinning swaps the children's native linear handles; the graphed bsz-1 path built by
        # load_local captured the old ones and, through them, the original VRAM trellis. Rebuild
        # it against the pinned linears so the moved weights are actually released
        super().pin_linears()
        if self.device is not None:
            self.load_local(self.device)


    def act_xielu_torch(self, x):
        alpha_p = nn.functional.softplus(self.alpha_p.float()).item()
        alpha_n = nn.functional.softplus(self.alpha_n.float()).item() + 0.5
        eps = torch.tensor([-9.9838e-07], device = x.device)
        return torch.where(
            x > 0,
            alpha_p * x * x + 0.5 * x,
            (torch.expm1(torch.min(x, eps)) - x) * alpha_n + 0.5 * x,
        ).half()


    def act_xielu(self, x):
        y = torch.empty_like(x, dtype = torch.half)
        ext.xielu(x, y, self.alpha_p, self.alpha_n)
        return y


    def _lora_refresh(self):
        # The graphed decode path needs the up/down adapters handed to the C++ linears
        # (lora_graphed syncs them); recomputed only when an adapter was attached or detached
        self._lora_epoch = lora_epoch.value
        self._lora_bc = lora_graphed(*self.ups, *self.downs)

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:

        # Fused C++ path for single-token decode, replayed through an internal CUDA graph from
        # the third invocation on
        if self._lora_epoch != lora_epoch.value:
            self._lora_refresh()
        bsz, q_len, _ = x.shape
        use_lora = params.get("use_lora", True)
        if (
            self.bc is not None and bsz == 1 and q_len == 1 and
            x.dtype == torch.float16 and x.is_contiguous() and (self._lora_bc or not use_lora)
        ):
            d = torch.empty((bsz, q_len, self.out_size), dtype = out_dtype or self.out_dtype, device = x.device)
            self.bc.run_bsz1(x, d, use_lora)
            if self.tp_reduce:
                self.tp_collect(params["backend"], d)
            return to2(d, out_dtype, self.out_dtype)

        qs = params.get("q_mlp_slice")
        r = [qs] if qs is not None else range(0, self.num_slices)
        rows = bsz * q_len
        sub = _mlp_sub_chunk
        if (
            sub > 0 and rows > sub and self.num_slices > 0 and
            "capture" not in params and "capture_sens" not in params
        ):
            x2 = x.reshape(1, rows, x.shape[-1])
            if not x2.is_contiguous():
                x2 = x2.contiguous()
            d = None
            for r0 in range(0, rows, sub):
                r1 = min(r0 + sub, rows)
                d_sub = self._forward_slices(x2[:, r0:r1], params, r)
                if d is None:
                    d = torch.empty((1, rows, d_sub.shape[-1]), dtype = d_sub.dtype, device = d_sub.device)
                d[:, r0:r1].copy_(d_sub)
                del d_sub
            d = d.view(bsz, q_len, -1)
        else:
            d = self._forward_slices(x, params, r)

        if self.tp_reduce:
            self.tp_collect(params["backend"], d)

        return to2(d, out_dtype, self.out_dtype)


    def _forward_slices(self, x: torch.Tensor, params: dict, r) -> torch.Tensor:
        d = None
        for s in r:
            u = self.ups[s].forward(x, params)
            # TODO: mixed precision activation kernel?

            a = self.activation_fn_call(u)
            if self.interm_dtype == torch.float:
                a = a.half()

            d_ = self.downs[s].forward(a, params)

            if d is None: d = d_
            else: d += d_
            del d_
        return d


    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.alpha_p is not None:
            t[self.key_alpha_p] = self.alpha_p
        if self.alpha_n is not None:
            t[self.key_alpha_n] = self.alpha_n
        return t


    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        storage = 0
        ims = min(self.intermediate_size, self.intermediate_split_size)
        for u in self.ups: storage += u.storage_size()
        for d in self.downs: storage += d.storage_size()
        overhead_d = self.hidden_size * (self.out_dtype or torch.half).itemsize
        overhead_s = 2 * ims * (self.interm_dtype or torch.half).itemsize
        if self.interm_dtype != torch.half:
            overhead_s += ims * torch.half.itemsize
        recons = max(
            self.ups[0].recons_size(),
            self.downs[0].recons_size()
        )
        slice = self.num_slices > 1
        tpa = TPAllocation(
            key = self.key,
            channel_width = 1 if slice else 128,
            channel_unit = "slices" if slice else "channels",
            storage_per_device = 0,
            storage_to_split = storage,
            overhead_per_device = overhead_d,
            overhead_to_split = overhead_s,
            recons_temp = recons,
            channels_to_split = self.num_slices if slice else self.ups[0].out_features // 128,
            limit_key = "mlp"
        )
        return [tpa]


    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."
        assert self.pad_to == 128, "Cannot export module for TP unless pad_to == 128."

        def _export(child):
            nonlocal producer
            return child.tp_export(plan, producer) if child is not None else None

        return {
            "cls": MLP,
            "kwargs": {
                "key": self.key,
                "hidden_size": self.hidden_size,
                "intermediate_size": self.intermediate_size,
                "activation_fn": self.activation_fn,
                "act_limit": self.act_limit,
                "out_dtype": self.out_dtype,
                "interm_dtype": self.interm_dtype,
                "intermediate_split_size": self.intermediate_split_size,
            },
            "alpha_p": producer.send(self.alpha_p),
            "alpha_n": producer.send(self.alpha_n),
            "ups": [_export(self.ups[i]) for i in range(self.num_slices)],
            "downs": [_export(self.downs[i]) for i in range(self.num_slices)],
            "device": self.device,
        }


    @staticmethod
    def tp_import(local_context, exported, plan, **kwargs):
        consumer = local_context["consumer"]
        key = exported["kwargs"]["key"]
        device = local_context["device"]
        first, last, unit = plan[key]
        num_slices = len(exported["ups"])

        if first >= last:
            num_slices = 0

        def _import_i_split(name, i, split):
            nonlocal exported, plan
            return exported[name][i]["cls"].tp_import_split(local_context, exported[name][i], plan, split) \
                if exported.get(name) else None

        def _import_i(name, i):
            nonlocal exported, plan
            return exported[name][i]["cls"].tp_import(local_context, exported[name][i], plan) \
                if exported.get(name) else None

        if num_slices == 1:
            assert unit == "channels"
            u_split = (True, first, last)
            d_split = (False, first, last)
            module = MLP(
                config = None,
                **exported["kwargs"],
                ups = [_import_i_split("ups", 0, u_split)],
                downs = [_import_i_split("downs", 0, d_split)],
            )

        elif num_slices > 1:
            assert unit == "slices"
            module = MLP(
                config = None,
                **exported["kwargs"],
                ups = [_import_i("ups", i) for i in range(first, last)],
                downs = [_import_i("downs", i) for i in range(first, last)],
            )

        else:
            module = MLP(
                config = None,
                **exported["kwargs"],
                ups = [],
                downs = [],
            )

        module.device = device
        module.alpha_p = consumer.recv(exported["alpha_p"], cuda = False)
        module.alpha_n = consumer.recv(exported["alpha_n"], cuda = False)
        if not kwargs.get("skip_reduction"):
            module.tp_reduce = True
            module.tp_owner = module.tp_single_owner(local_context, key)
        if module.num_slices == 1:
            module.load_local(device)
        torch.cuda.synchronize()
        return module


class GatedMLP(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        hidden_size: int,
        intermediate_size: int,
        key_up: str | None = None,
        key_gate: str | None = None,
        key_down: str | None = None,
        key_fused_gate_up: str | None = None,
        qmap: str | None = None,
        out_dtype: torch.dtype = None,
        activation_fn: str = "silu",
        intermediate_split_size: int | None = MAX_MLP_INTERMEDIATE,
        interm_dtype: torch.dtype = None,
        act_limit: float = 0.0,
        act_limit2: float = 0.0,
        pad_to = 128,
        gates: list[Linear | Module] = None,
        ups: list[Linear | Module] = None,
        downs: list[Linear | Module] = None,
        select_hq_bits: int = 0,
        qbits_key: str = "bits",
        interm_div: float = 1.0,
    ):
        super().__init__(config, key, None)

        self.out_dtype = out_dtype
        self.interm_dtype = interm_dtype
        # Activations whose act(gate) * up exceeds the fp16 range: up is scaled down before the
        # fp16 intermediate and the (fp32) output scaled back up. Needs interm_dtype and
        # out_dtype float so nothing else rounds
        self.interm_div = interm_div
        assert interm_div == 1.0 or (interm_dtype == torch.float and out_dtype == torch.float), \
            "GatedMLP: interm_div requires interm_dtype = out_dtype = torch.float"
        self.activation_fn = activation_fn
        self.intermediate_size = intermediate_size
        self.hidden_size = hidden_size
        self.intermediate_split_size = intermediate_split_size
        self.pad_to = pad_to
        self.act_limit = act_limit
        self.act_limit2 = act_limit2

        if key_fused_gate_up:
            assert not intermediate_split_size or intermediate_size <= intermediate_split_size, \
                "Cannot combine fused gate/up layers with MLP slicing"
            fkey = f"{key}.{key_fused_gate_up}"
            frange_gate = (0, intermediate_size)
            frange_up = (intermediate_size, 2 * intermediate_size)
        else:
            fkey, frange_gate, frange_up = None, None, None

        if gates is not None:
            assert ups is not None and len(ups) == len(gates)
            assert downs is not None and len(downs) == len(gates)
            self.num_slices = len(gates)
            self.gates = gates
            self.ups = ups
            self.downs = downs

        else:
            if intermediate_split_size and intermediate_size > intermediate_split_size:
                num_slices = (intermediate_size + intermediate_split_size - 1) // intermediate_split_size
                interm_slice = intermediate_size // num_slices // 128 * 128
                interm_split = [interm_slice for _ in range(num_slices)]
                interm_split[-1] += intermediate_size - sum(interm_split)
                self.num_slices = num_slices
            else:
                interm_split = [intermediate_size]
                self.num_slices = 1

            self.gates = []
            self.ups = []
            self.downs = []

            a = 0
            for idx, sp in enumerate(interm_split):
                b = a + sp

                if self.num_slices > 1:
                    s_key_g = f"{key}.{key_gate}.slice.{idx}"
                    s_key_u = f"{key}.{key_up}.slice.{idx}"
                    s_key_d = f"{key}.{key_down}.slice.{idx}"
                    a_key_g = f"{key}.{key_gate}"
                    a_key_u = f"{key}.{key_up}"
                    a_key_d = f"{key}.{key_down}"
                else:
                    s_key_g = f"{key}.{key_gate}"
                    s_key_u = f"{key}.{key_up}"
                    s_key_d = f"{key}.{key_down}"
                    a_key_g = None
                    a_key_u = None
                    a_key_d = None

                gate = Linear(
                    config = config,
                    key = s_key_g,
                    in_features = hidden_size,
                    out_features = b - a,
                    full_in_features = hidden_size,
                    full_out_features = intermediate_size,
                    first_in_feature = 0,
                    first_out_feature = a,
                    qmap = qmap + ".input" if qmap is not None else None,
                    fkey = fkey,
                    frange = frange_gate,
                    alt_key = a_key_g,
                    out_dtype = self.interm_dtype,
                    pad_to = pad_to,
                    select_hq_bits = select_hq_bits,
                    qgroup = key + ".gu",
                    qbits_key = qbits_key,
                )
                up = Linear(
                    config = config,
                    key = s_key_u,
                    in_features = hidden_size,
                    out_features = b - a,
                    full_in_features = hidden_size,
                    full_out_features = intermediate_size,
                    first_in_feature = 0,
                    first_out_feature = a,
                    qmap = qmap + ".input" if qmap is not None else None,
                    fkey = fkey,
                    frange = frange_up,
                    alt_key = a_key_u,
                    out_dtype = self.interm_dtype,
                    pad_to = pad_to,
                    select_hq_bits = select_hq_bits,
                    qgroup = key + ".gu",
                    qbits_key = qbits_key,
                )
                down = Linear(
                    config = config,
                    key = s_key_d,
                    in_features = b - a,
                    out_features = hidden_size,
                    full_in_features = intermediate_size,
                    full_out_features = hidden_size,
                    first_in_feature = a,
                    first_out_feature = 0,
                    qmap = qmap + ".down" if qmap is not None else None,
                    alt_key = a_key_d,
                    out_dtype = self.out_dtype,
                    allow_input_padding = True,
                    pad_to = pad_to,
                    select_hq_bits = select_hq_bits,
                    qgroup = key + ".d",
                    qbits_key = qbits_key,
                )

                self.ups.append(up)
                self.gates.append(gate)
                self.downs.append(down)

                self.register_submodule(up)
                self.register_submodule(gate)
                self.register_submodule(down)

                a = b

        match activation_fn:
            case "silu": self.activation_fn_call = ext.silu_mul
            case "relu2": self.activation_fn_call = ext.relu2_mul
            case "gelu": self.activation_fn_call = ext.gelu_mul
            case "swiglu_softcap": self.activation_fn_call = self._swiglu_softcap_mul

        self.tp_reduce = False
        self.multi_gu: list[MultiLinear | None] = [None] * self.num_slices

        self.bc = None
        self.bsz1_pa_args = []
        # Runtime LoRA routing, refreshed when an adapter is attached or detached
        self._lora_epoch = -1
        self._lora_gu = False
        self._lora_bc = True


    @override
    def optimizer_targets(self):
        g, u, d = [], [], []
        for m in self.gates: g += m.optimizer_targets()
        for m in self.ups: u += m.optimizer_targets()
        for m in self.downs: d += m.optimizer_targets()
        return [[g + u, d]]


    @override
    def can_defer_load(self):
        if self.num_slices > 1: return False
        return super().can_defer_load()


    @override
    def load(self, device: torch.Device, load_slice: int | None = None, **kwargs):
        if load_slice is None:
            super().load(device, **kwargs)
        else:
            self.gates[load_slice].load(device, **kwargs)
            self.ups[load_slice].load(device, **kwargs)
            self.downs[load_slice].load(device, **kwargs)

        self.load_local(device, load_slice or 0, **kwargs)


    def load_local(self, device: torch.Device, load_slice: int, **kwargs):
        # Test if gate and up proj can be fused
        if (
            not self.config.infer_params.no_reconstruct and
            device != torch.device("cpu") and
            self.gates[load_slice].quant_type == "exl3" and
            self.ups[load_slice].quant_type == "exl3" and
            self.gates[load_slice].out_features == self.ups[load_slice].out_features and
            self.gates[load_slice].inner.K == self.ups[load_slice].inner.K and
            self.gates[load_slice].inner.bias is None and
            self.ups[load_slice].inner.bias is None and
            self.config.infer_params.use_mgemm(
                self.gates[load_slice].inner.K,
                self.gates[load_slice].out_features,
                self.gates[load_slice].inner.mul1 and self.ups[load_slice].inner.mul1,
                self.device,
            )
        ):
            self.multi_gu[load_slice] = MultiLinear(self.device, [self.gates[load_slice], self.ups[load_slice]])

        # Graphed bsz-1 path: fused gate+up mgemm when available, otherwise two separate GEMV
        # calls (the unfused configuration the int8-activation GEMV mode prefers)
        # (not with interm_div: the graph has no hook for the pre-activation rescale)
        self.bc = None
        if self.num_slices == 1 and self.interm_div == 1.0 and self.downs[0].inner.bc is not None:
            mgu = self.multi_gu[0]
            g0, u0 = self.gates[0], self.ups[0]
            can_separate = (
                mgu is None and
                g0.quant_type == "exl3" and g0.inner.bc is not None and
                u0.quant_type == "exl3" and u0.inner.bc is not None and
                g0.out_features == u0.out_features
            )
            if mgu is not None or can_separate:
                out_f = mgu.out_features if mgu is not None else g0.out_features
                self.bsz1_pa_args = [
                    (device, (2, MAX_BSZN, self.hidden_size), torch.half, "gu"),
                    (device, (2, MAX_BSZN, out_f), self.interm_dtype, "a1"),
                    (device, (1, MAX_BSZN, out_f), torch.half, "a2"),
                    (device, (1, MAX_BSZN, out_f), torch.half, "down_xh"),
                ]
                self.bc = ext.BC_GatedMLP(
                    *(g_tensor_cache.get(*arg) for arg in self.bsz1_pa_args),
                    mgu.ptrs_trellis if mgu is not None else None,
                    mgu.ptrs_suh if mgu is not None else None,
                    mgu.ptrs_svh if mgu is not None else None,
                    mgu.K if mgu is not None else 0,
                    bool(mgu.mcg) if mgu is not None else False,
                    bool(mgu.mul1) if mgu is not None else False,
                    self.activation_fn == "silu",
                    self.activation_fn == "gelu",
                    self.activation_fn == "relu2",
                    # gate/up handles are bound in the fused form too, for their runtime LoRA
                    # nodes (the fused mgemm reads the pointer tables, not the handles)
                    g0.inner.bc if g0.quant_type == "exl3" else None,
                    u0.inner.bc if u0.quant_type == "exl3" else None,
                    self.downs[0].inner.bc,
                    self.act_limit,
                    self.activation_fn == "swiglu_softcap",
                    self.act_limit2,
                )

    def _swiglu_softcap_mul(self, g, u, a, limit):
        ext.softcap_swiglu_mul(g, u, a, limit, self.act_limit2)


    @override
    def unload(self):
        super().unload()

        if self.bc is not None:
            # for arg in self.bsz1_pa_args:
            #     g_tensor_cache.drop(*arg)
            self.bc = None
            self.bsz1_pa_args = []

        for i in range(self.num_slices):
            if self.multi_gu[i] is not None:
                self.multi_gu[i].unload()
                self.multi_gu[i] = None


    @override
    def pin_linears(self):
        # As MLP.pin_linears, plus the fused gate/up MultiLinear: its pointer table holds raw
        # device addresses of the pre-pin trellis tensors, which the prefill path would otherwise
        # keep reading after those tensors are freed
        super().pin_linears()
        if self.device is None:
            return
        for i in range(self.num_slices):
            if self.multi_gu[i] is not None:
                self.multi_gu[i].unload()
                self.multi_gu[i] = None
        self.load_local(self.device, 0)


    def _lora_refresh(self):
        # The fused paths bypass Linear.forward, which is what applies a runtime LoRA. The BC
        # graph fuses the whole MLP (gate/up/act/down) and adds the gate/up deltas before the
        # activation and the down delta on its output itself, once the adapters are handed to
        # the projections' C++ linears (lora_graphed syncs them); an adapter it can't take
        # forces the slower branches. The mgemm branch adds the gate/up deltas onto its output
        # pre-activation itself (_lora_gu), and down goes through Linear.forward. Recomputed
        # only when an adapter was attached or detached
        self._lora_epoch = lora_epoch.value
        self._lora_gu = has_runtime_lora(*self.gates, *self.ups)
        self._lora_bc = lora_graphed(*self.gates, *self.ups, *self.downs)

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        bsz, q_len, dim = x.shape
        if self._lora_epoch != lora_epoch.value:
            self._lora_refresh()

        if self.num_slices == 0:
            d = torch.zeros_like(x, dtype = self.out_dtype)
            if self.tp_reduce:
                self.tp_collect(params["backend"], d, False)
        else:
            qs = params.get("q_mlp_slice")
            r = [qs] if qs is not None else range(0, self.num_slices)
            rows = bsz * q_len
            sub = _mlp_sub_chunk
            if (
                sub > 0 and rows > sub and
                "capture" not in params and "capture_sens" not in params
            ):
                x2 = x.reshape(1, rows, dim)
                if not x2.is_contiguous():
                    x2 = x2.contiguous()
                d = None
                for r0 in range(0, rows, sub):
                    r1 = min(r0 + sub, rows)
                    d_sub = self._forward_chunk(x2[:, r0:r1], params, r, None)
                    if d is None:
                        d = torch.empty((1, rows, d_sub.shape[-1]), dtype = d_sub.dtype, device = d_sub.device)
                    d[:, r0:r1].copy_(d_sub)
                    del d_sub
                d = d.view(bsz, q_len, -1)
            else:
                d = self._forward_chunk(x, params, r, out_dtype)

            if self.tp_reduce:
                self.tp_collect(params["backend"], d)

        return to2(d, out_dtype, self.out_dtype)


    def _forward_chunk(
        self,
        x: torch.Tensor,
        params: dict,
        r,
        out_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        bsz, q_len, dim = x.shape
        d = None

        use_lora = params.get("use_lora", True)
        gu_lora = use_lora and self._lora_gu

        for s in r:

            if self.bc is not None and bsz * q_len <= DECODE_MAX_BSZ and (self._lora_bc or not use_lora):
                d = torch.empty_like(x, dtype = out_dtype or self.out_dtype)
                xv = x.view(1, bsz * q_len, dim)     # local view: x itself feeds every slice
                self.bc.run_bszN(xv, d.view(xv.shape), use_lora)

            elif self.multi_gu[s] is None or bsz * q_len > 32:
                g = self.gates[s].forward(x, params)
                u = self.ups[s].forward(x, params)
                if "capture_sens" in params:
                    capture_out_sensitivity(
                        params["capture_sens"], self.gates[s], self.ups[s], self.downs[s],
                        g, u, self.activation_fn, self.act_limit, act_limit2 = self.act_limit2
                    )

                # Fused gated activation + input Hadamard + INT8 quant directly into down_proj,
                # skipping the large intermediate FP16 round-trip (g/u -> act -> had_quant).
                act_id = _FUSED_INT8_ACT_IDS.get(self.activation_fn, -1)
                down_lin = self.downs[s]
                down_inner = getattr(down_lin, "inner", None)
                rows = bsz * q_len
                if (
                    act_id >= 0
                    and isinstance(down_inner, LinearEXL3)
                    and down_lin.out_features > 0
                    and not down_lin.lora_a_tensors
                    and not (down_lin.qmap and "capture" in params)
                    and g.shape[-1] == down_lin.in_features
                    and g.dtype in (torch.half, torch.float)
                    and g.dtype == u.dtype
                    and down_inner.can_int8_prefill(rows, params)
                ):
                    gc = g.view(rows, down_inner.in_features)
                    uc = u.view(rows, down_inner.in_features)
                    if not gc.is_contiguous(): gc = gc.contiguous()
                    if not uc.is_contiguous(): uc = uc.contiguous()
                    xq = g_tensor_cache.get_scratch(gc.device, rows * down_inner.in_features, torch.int8, "int8_xq", rows).view(rows, down_inner.in_features)
                    row_scales = g_tensor_cache.get_scratch(gc.device, rows, torch.float32, "int8_rs", rows)
                    ext.act_mul_had_r_128_quant_int8(
                        gc, uc, xq, row_scales, down_inner.suh, act_id, self.act_limit, 1.0 / self.interm_div
                    )
                    out_shape = g.shape[:-1] + (down_inner.out_features,)
                    del g, u, gc, uc
                    d_ = down_inner.reconstruct_igemm_quantized(xq, row_scales, out_shape, down_lin.out_dtype)
                    if down_lin.trim_padded_out and down_lin.out_features != down_lin.out_features_unpadded:
                        d_ = d_[..., :down_lin.out_features_unpadded].contiguous()
                    if down_lin.pre_scale != 1.0:
                        d_ *= down_lin.pre_scale
                    if down_lin.softcap != 0.0:
                        ext.softcap(d_, d_, down_lin.softcap)
                    if down_lin.post_scale != 1.0:
                        d_ *= down_lin.post_scale
                else:
                    a = torch.empty_like(u, dtype = torch.half) if self.interm_dtype != torch.half else u
                    if self.interm_div != 1.0:
                        u *= 1.0 / self.interm_div   # act(g) * u is linear in u
                    self.activation_fn_call(g, u, a, self.act_limit)
                    d_ = down_lin.forward(a, params)

                if d is None: d = d_
                else: d += d_
                del d_

            else:
                xv = x.view(1, bsz * q_len, dim)     # local view: x itself feeds every slice
                guh = torch.empty((2, bsz * q_len, dim), dtype = torch.half, device = x.device)
                gu = torch.empty((2, bsz * q_len, self.multi_gu[s].out_features), dtype = self.interm_dtype, device = x.device)
                ext.exl3_mgemm(
                    xv,
                    self.multi_gu[s].ptrs_trellis,
                    gu,
                    self.multi_gu[s].ptrs_suh,
                    guh,
                    self.multi_gu[s].ptrs_svh,
                    None,
                    None,
                    self.multi_gu[s].K,
                    -1,
                    self.multi_gu[s].mcg,
                    self.multi_gu[s].mul1,
                    -1,
                    -1,
                    0,
                    1, None, None)
                g = gu[0].view(bsz, q_len, self.multi_gu[s].out_features)
                u = gu[1].view(bsz, q_len, self.multi_gu[s].out_features)
                if gu_lora:
                    xf = x.view(bsz * q_len, dim)
                    self.gates[s].apply_lora(xf, g.view(bsz * q_len, -1))
                    self.ups[s].apply_lora(xf, u.view(bsz * q_len, -1))

                a = torch.empty_like(u, dtype = torch.half) if self.interm_dtype != torch.half else u
                if self.interm_div != 1.0:
                    u *= 1.0 / self.interm_div   # act(g) * u is linear in u
                self.activation_fn_call(g, u, a, self.act_limit)
                d_ = self.downs[s].forward(a, params)

                if d is None: d = d_
                else: d += d_
                del d_

        if self.interm_div != 1.0:
            d *= self.interm_div

        return d


    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        storage = 0
        ims = min(self.intermediate_size, self.intermediate_split_size)
        for g in self.gates: storage += g.storage_size()
        for u in self.ups: storage += u.storage_size()
        for d in self.downs: storage += d.storage_size()
        overhead_d = self.hidden_size * (self.out_dtype or torch.half).itemsize
        overhead_s = 2 * ims * (self.interm_dtype or torch.half).itemsize
        if self.interm_dtype != torch.half:
            overhead_s += ims * torch.half.itemsize
        recons = max(
            self.gates[0].recons_size(),
            self.ups[0].recons_size(),
            self.downs[0].recons_size()
        )
        slice = self.num_slices > 1
        tpa = TPAllocation(
            key = self.key,
            channel_width = 1 if slice else 128,
            channel_unit = "slices" if slice else "channels",
            storage_per_device = 0,
            storage_to_split = storage,
            overhead_per_device = overhead_d,
            overhead_to_split = overhead_s,
            recons_temp = recons,
            channels_to_split = self.num_slices if slice else self.ups[0].out_features // 128,
            limit_key = "mlp"
        )
        return [tpa]


    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."
        assert self.pad_to == 128, "Cannot export module for TP unless pad_to == 128."

        def _export(child):
            nonlocal producer
            return child.tp_export(plan, producer) if child is not None else None

        return {
            "cls": GatedMLP,
            "kwargs": {
                "key": self.key,
                "hidden_size": self.hidden_size,
                "intermediate_size": self.intermediate_size,
                "activation_fn": self.activation_fn,
                "out_dtype": self.out_dtype,
                "interm_dtype": self.interm_dtype,
                "interm_div": self.interm_div,
                "intermediate_split_size": self.intermediate_split_size,
                "act_limit": self.act_limit,
                "act_limit2": self.act_limit2,
            },
            "gates": [_export(self.gates[i]) for i in range(self.num_slices)],
            "ups": [_export(self.ups[i]) for i in range(self.num_slices)],
            "downs": [_export(self.downs[i]) for i in range(self.num_slices)],
            "device": self.device,
        }


    @staticmethod
    def tp_import(local_context, exported, plan, **kwargs):
        key = exported["kwargs"]["key"]
        device = local_context["device"]
        num_slices = len(exported["gates"])
        replicated = key not in plan
        if not replicated:
            first, last, unit = plan[key]
            if first >= last:
                num_slices = 0

        def _import_i_split(name, i, split):
            nonlocal exported, plan
            return exported[name][i]["cls"].tp_import_split(local_context, exported[name][i], plan, split) \
                if exported.get(name) else None

        def _import_i(name, i):
            nonlocal exported, plan
            return exported[name][i]["cls"].tp_import(local_context, exported[name][i], plan) \
                if exported.get(name) else None

        if replicated:
            module = GatedMLP(
                config = None,
                **exported["kwargs"],
                gates = [_import_i("gates", i) for i in range(num_slices)],
                ups = [_import_i("ups", i) for i in range(num_slices)],
                downs = [_import_i("downs", i) for i in range(num_slices)],
            )

        elif num_slices == 1:
            assert unit == "channels"
            gu_split = (True, first, last)
            d_split = (False, first, last)
            exported["kwargs"]["intermediate_size"] = last - first
            module = GatedMLP(
                config = None,
                **exported["kwargs"],
                gates = [_import_i_split("gates", 0, gu_split)],
                ups = [_import_i_split("ups", 0, gu_split)],
                downs = [_import_i_split("downs", 0, d_split)],
            )

        elif num_slices > 1:
            assert unit == "slices"
            module = GatedMLP(
                config = None,
                **exported["kwargs"],
                gates = [_import_i("gates", i) for i in range(first, last)],
                ups = [_import_i("ups", i) for i in range(first, last)],
                downs = [_import_i("downs", i) for i in range(first, last)],
            )

        else:
            module = GatedMLP(
                config = None,
                **exported["kwargs"],
                gates = [],
                ups = [],
                downs = [],
            )

        module.device = device
        if not kwargs.get("skip_reduction"):
            module.tp_reduce = True
            module.tp_owner = module.tp_single_owner(local_context, key)
        for i in range(module.num_slices):
            module.load_local(device, i)
        torch.cuda.synchronize()
        return module
