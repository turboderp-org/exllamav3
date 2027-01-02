from __future__ import annotations
from typing_extensions import override
import os
import torch
import torch.nn.functional as F
from ..model.config import Config
from ..util.device_copy import host_to_device
from ..util.tensor import to2
from . import Module, Linear
from .multilinear import MultiLinear
from ..ext import exllamav3_ext as ext
from ..util.backend import ROCM, MOE_FUSED_ROWS, MOE_BATCH_RECON, MOE_MTILE, DECODE_MAX_BSZ
from dataclasses import dataclass, replace
from .mlp import MLP, GatedMLP, capture_out_sensitivity, capture_out_sensitivity_batched, MAX_BSZN
from .linear import has_runtime_lora, lora_graphed, lora_epoch
from .rmsnorm import RMSNorm
from .layernorm import LayerNorm
from .block_sparse_mlp_cpu import BlockSparseMLP_CPU
from .moe_batch_recon import PAD_MAX, RECON_ROWS, worst_case_bytes
from ..model.model_tp_alloc import TPAllocation
from ..util import profile_opt
from ..util.tensor import g_tensor_cache, buffered_interleaved_arange
from .block_sparse_mlp_routing import (
    RoutingCFG, ROUTING_ACT_SIGMOID, ROUTING_ACT_SQRTSP,
    routing_std, routing_std_bias, routing_ds3, routing_ds3_logit, routing_dots, routing_sqrtsp, routing_sqrtsp_hash,
    routing_ernie,
    _routing_buffers, _gate_t, _esb_h,
)

# Row capacity of the fused MoE kernel's per-group temp buffers (experts with more assigned
# rows take the reconstruct paths); EXL3_MOE_FUSED_ROWS overrides for tuning sweeps (per-backend
# defaults in util/backend.py)
TEMP_ROWS_FUSED = MOE_FUSED_ROWS
TEMP_ROWS_GRAPH = 32
# Batched reconstruct tier for the experts above the fused kernel's row capacity at prefill
# (moe_batch_recon.py); EXL3_MOE_BATCH_RECON=0 restores the per-expert reconstruct loop
BATCH_RECON = MOE_BATCH_RECON
# Row tiles for the fused kernel: experts with more than MTILE_T1 rows run through a 32-row tile
# instance, more than MTILE_T2 through a 64-row one (32 for the N = 256 shape), each its own
# launch over its expert range (mul1 codebook only). EXL3_MOE_MTILE=0 keeps the single 16-row
# launch
MTILE = MOE_MTILE
MTILE_T1, MTILE_T2 = 16, 32
# Fused-kernel row capacity per expert when the wide tiles apply: with them the fused kernel
# beats the batched reconstruct tier up to 256 rows (Qwen3.8 4k chunk: 128 -> 256 rows +3%)
FUSED_ROWS_WIDE = int(os.environ.get("EXL3_MOE_FUSED_ROWS_WIDE", 256))
# Deterministic (slot + gather) accumulation for the fused kernel's outputs; EXL3_MOE_FUSED_DET=0
# restores the atomic adds
FUSED_DET = os.environ.get("EXL3_MOE_FUSED_DET", "1") != "0"
# Prefill internal sub-chunk size (shared experts accumulation + FUSED_DET scratch wave cap); 0 disables
_moe_sub_chunk = int(os.environ.get("EXL3_PREFILL_SUB_CHUNK", "4096"))
# On ROCm, batched reconstruct down projection writes fp16 slots (gathered and weighted in fp32
# by exl3_moe_gather). Cuts hgemm_batched down latency across RDNA3/4 (gfx1100 -60%..-78%,
# gfx1200 -12%..-17%, gfx1201 -11%..-27%), halves gather memory traffic (-44%), and doubles the
# wave slot cap at equal scratch VRAM.
RECON_FP16_OUT = ROCM

_count_bins_cache = {}

def _count_bins(device: torch.device, n: int, dtype: torch.dtype) -> torch.Tensor:
    key = (device, n, dtype)
    t = _count_bins_cache.get(key)
    if t is None:
        t = _count_bins_cache[key] = torch.arange(n, dtype = dtype, device = device)
    return t

def _index_accum(dst: torch.Tensor, idx: torch.Tensor, src: torch.Tensor):
    # dst[idx] += src for unique idx (a token picks each expert at most once). On ROCm/RDNA4 fp32
    # global atomics run at ~25 GB/s, so gather + add + scatter is ~5x faster; CUDA keeps atomic index_add_.
    if ROCM:
        dst.index_copy_(0, idx, dst.index_select(0, idx).add_(src))
    else:
        dst.index_add_(0, idx, src)

@dataclass
class FusedBuffers:
    temp_state_g: torch.Tensor
    temp_state_u: torch.Tensor
    temp_intermediate_g: torch.Tensor
    temp_intermediate_u: torch.Tensor



@dataclass
class ExpertsCFG:
    yh: torch.Tensor
    interm_g: torch.Tensor
    interm_u: torch.Tensor
    interm_a: torch.Tensor
    out_d: torch.Tensor
    out_d2: torch.Tensor
    min_expert: int
    max_expert: int
    out_bszn: torch.Tensor | None = None   # (MAX_BSZN, H) fp32 routed sum of the bsz<=MAX_BSZN path


# Debug: replicate the router on every TP rank and compare local vs broadcast selections
_routing_check = os.environ.get("EXL3_TP_ROUTING_CHECK", "0") != "0"
# Shared expert as a one-expert fused decode launch (see BC_BlockSparseMLP::sh_coop); 0 keeps the
# three-launch BC_GatedMLP graph
_moe_shared_coop = os.environ.get("EXL3_MOE_SHARED_COOP", "1") != "0"

# Runtime LoRA on the routed experts, decode-sized calls: the experts' A and B are kept stacked per
# projection and the low-rank deltas of every (row, pick) of a layer are computed in a few batched
# launches instead of two per expert projection (_ExpertLoRABank). EXL3_MOE_LORA_BANK=0 keeps the
# per-expert loop everywhere. Above LORA_BANK_MAX_ASN assignments (prefill) the loop runs as before;
# up to LORA_BANK_GATHER_ASN the stacks are gathered per assignment, beyond that every row is
# projected against all experts and masked (for num_experts <= 128)
_moe_lora_bank = os.environ.get("EXL3_MOE_LORA_BANK", "1") != "0"
LORA_BANK_MAX_ASN = int(os.environ.get("EXL3_MOE_LORA_BANK_MAX", "256"))
LORA_BANK_GATHER_ASN = 64


class _ExpertLoRABank:
    """One adapter's A/B for a layer's routed experts, stacked: a [E, r, in], b [E, r, out] per projection.
    The per-expert tensors registered on the Linears are replaced by views of the stacks (no second copy)"""

    def __init__(self, stacks):
        self.stacks = stacks        # {"gate"|"up"|"down": (a, b)}

    @staticmethod
    def build(gates, ups, downs):
        groups = {"up": ups, "down": downs}
        if gates:
            groups["gate"] = gates
        key = None
        for linears in groups.values():
            for l in linears:
                if (
                    len(l.lora_a_tensors) != 1 or len(l.lora_b_tensors) != 1 or
                    l.pre_scale != 1.0 or l.post_scale != 1.0 or l.softcap != 0.0 or l.inner is None
                ):
                    return None
                k = next(iter(l.lora_a_tensors))
                if key is None:
                    key = k
                if k is not key or k not in l.lora_b_tensors:
                    return None
        # Validate all groups before stacking or mutating any Linear's adapter dicts
        for linears in groups.values():
            a0, b0 = linears[0].lora_a_tensors[key], linears[0].lora_b_tensors[key]
            for l in linears:
                a, b = l.lora_a_tensors[key], l.lora_b_tensors[key]
                if (
                    a.shape != a0.shape or b.shape != b0.shape or a.dtype != torch.half or b.dtype != torch.half or
                    a.device != a0.device or b.device != a0.device or a.shape[0] != b.shape[0] or
                    a.shape[1] != l.in_features or b.shape[1] < l.out_features_unpadded
                ):
                    return None
        stacks = {}
        for name, linears in groups.items():
            sa = torch.stack([l.lora_a_tensors[key] for l in linears])
            sb = torch.stack([l.lora_b_tensors[key] for l in linears])
            for i, l in enumerate(linears):
                l.lora_a_tensors[key] = sa[i]
                l.lora_b_tensors[key] = sb[i]
                # Refresh any per-linear graph binding (_lora_graph_src / BC_LoRA) onto the
                # contiguous stack views so the original per-expert allocations are freed immediately
                if getattr(l, "_lora_graph_src", None):
                    l.lora_sync()
            stacks[name] = (sa, sb)
        return _ExpertLoRABank(stacks)

    def add(self, name: str, x: torch.Tensor, es: torch.Tensor, mask: torch.Tensor | None, out: torch.Tensor):
        """out[i] += (x[i] @ a[es[i]].T) @ b[es[i]] for every assignment i (x half, rows sorted by expert)"""
        a, b = self.stacks[name]
        n = x.shape[0]
        w = min(out.shape[1], b.shape[2])
        if mask is None:
            h = torch.bmm(a.index_select(0, es), x.unsqueeze(2))
            delta = torch.bmm(h.transpose(1, 2), b.index_select(0, es)).squeeze(1)
        else:
            E, r = a.shape[0], a.shape[1]
            h = x @ a.view(E * r, -1).T
            h.view(n, E, r).mul_(mask)
            if out.dtype == torch.half and w == out.shape[1] == b.shape[2]:
                out.addmm_(h, b.view(E * r, -1))
                return
            delta = h @ b.view(E * r, -1)
        if w == out.shape[1]:
            out += delta if w == delta.shape[1] else delta[:, :w]
        else:
            out[:, :w] += delta[:, :w]

# Router types whose selection runs entirely on the deterministic ext paths (routing_gemm.cu +
# fixed-order top-k with FMA-only activations), so under tensor parallelism every rank can route
# for itself on the (rank-identical) residual stream instead of receiving the selection by
# broadcast from the output rank: two collectives per MoE layer per token fewer. Every router in
# use is on those paths except the grouped DS3 router (n_group > 1, Ling 3.x), which is still
# torch-composed (fp32 logits) and keeps the broadcast
_replicated_router_types = ("std", "std_bias", "dots", "sqrtsp", "sqrtsp_hash", "ernie")
_routing_check_stats = {}

def _routing_check_compare(key, local_sel, local_w, sel, w):
    import atexit
    # Stats split by row-count class: single-row calls (fixed-order routing GEMV), other
    # decode-sized calls (<= 32 rows: fused mix path upstream, hgemm routing logits) and
    # prefill-sized calls (tiled mix path, hgemm routing logits)
    R = sel.shape[0]
    key = (key, "bsz1" if R == 1 else "decode" if R <= 32 else "prefill")
    st = _routing_check_stats.get(key)
    if st is None:
        st = _routing_check_stats[key] = {"rows": 0, "sel_mismatch": 0, "w_maxdiff": 0.0, "calls": 0}
        if len(_routing_check_stats) == 1:
            def report():
                for cls in ("bsz1", "decode", "prefill"):
                    vs = [v for k, v in _routing_check_stats.items() if k[1] == cls]
                    if not vs: continue
                    rows = sum(v["rows"] for v in vs); mism = sum(v["sel_mismatch"] for v in vs)
                    wmax = max(v["w_maxdiff"] for v in vs)
                    print(f" -- routing-check (pid {os.getpid()}) [{cls}]: {rows} rows over {len(vs)} layers, "
                          f"selection mismatches {mism} ({mism / max(rows, 1) * 100:.4f}%), max weight diff {wmax:.3e}", flush = True)
            atexit.register(report)
    ls = torch.sort(local_sel, dim = 1).values; bs = torch.sort(sel, dim = 1).values
    same = (ls == bs).all(dim = 1)
    st["rows"] += sel.shape[0]; st["calls"] += 1
    st["sel_mismatch"] += int((~same).sum().item())
    if same.any():
        # weights compared in the sorted-expert order on agreeing rows
        lw = torch.gather(local_w, 1, torch.sort(local_sel, dim = 1).indices)[same]
        bw = torch.gather(w, 1, torch.sort(sel, dim = 1).indices)[same]
        st["w_maxdiff"] = max(st["w_maxdiff"], float((lw.float() - bw.float()).abs().max().item()))


class MoETPAllocation(TPAllocation):
    """MoE prefill scratch scales with the routed rows a rank receives, not linearly with its share
    of experts (see BlockSparseMLP.tp_prefill_bound)"""

    def __init__(self, module: BlockSparseMLP, tensor_split: bool, **kwargs):
        super().__init__(**kwargs)
        self.module = module
        self.tensor_split = tensor_split

    def overhead(self, tokens: int, s: int, channels: int) -> int:
        return super().overhead(tokens, s, channels) + \
            self.module.tp_prefill_bound(tokens, s, channels, self.tensor_split)


class BlockSparseMLP(BlockSparseMLP_CPU, Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        num_experts_per_tok: int,
        num_local_experts: int | None = None,
        latent_size: int | None = None,
        key_latent_in: str | None = None,
        key_latent_out: str | None = None,
        latent_in: Linear | None = None,
        latent_out: Linear | None = None,
        latent_hq_bits: int = 0,
        key_up: str | None = None,
        key_gate: str | None = None,
        key_down: str | None = None,
        key_gate_split: str | None = None,
        key_up_split: str | None = None,
        key_gate_up_split: str | None = None,
        key_down_split: str | None = None,
        key_routing_gate: str | None = None,
        key_shared_gate: str | None = None,
        key_e_score_bias: str | None = "gate.e_score_correction_bias",
        key_e_score_bias_vl: str | None = None,
        key_tid2eid: str | None = None,
        key_per_expert_scale: str | None = None,
        qmap: str | None = None,
        out_dtype: torch.dtype = None,
        activation_fn: str = "silu",
        act_limit: float = 0.0,
        act_limit2: float = 0.0,
        interm_dtype: torch.dtype = None,
        interm_div: float = 1.0,
        router_type: str = "std",
        router_dtype: torch.dtype = torch.half,
        routing_gate: Linear | None = None,
        shared_gate: Linear | None = None,
        routed_scaling_factor: float | None = None,
        n_group: int | None = None,
        topk_group: int | None = None,
        shared_experts: MLP | GatedMLP | None = None,
        shared_experts_post_norm: RMSNorm | LayerNorm | None = None,
        router_pre_norm: RMSNorm | LayerNorm | None = None,
        routed_pre_norm: RMSNorm | LayerNorm | None = None,
        routed_latent_norm: RMSNorm | LayerNorm | None = None,
        routed_post_norm: RMSNorm | LayerNorm | None = None,
        gates: list[Linear | Module] = None,
        ups: list[Linear | Module] = None,
        downs: list[Linear | Module] = None,
        routing_first: int | None = None,
        routing_last: int | None = None,
        routing_device: int | None = None,
        transposed_load: bool = True,
        transpose_fused_weights: bool = True,
        ftranspose_after_load: bool = True,
        frange_dim: int = 0,
        gate_up_interleaved: bool = False,
        alt_residual_channel: bool = False,
        qbits_key: str = "bits"
    ):
        super().__init__(config, key, None)

        self.interm_dtype = interm_dtype
        self.interm_div = interm_div
        self.router_type = router_type
        # Precision of the logits the top-k selects on (std routers): torch.float keeps the
        # fp32 router projection instead of its fp16 rounding
        assert router_dtype in (torch.half, torch.float), "router_dtype must be torch.half or torch.float"
        assert router_dtype == torch.half or router_type in ("std", "std_bias"), \
            "fp32 router logits are implemented for the std routers"
        self.router_dtype = router_dtype
        if interm_div != 1.0:
            assert router_type in ("dots", "ds3", "ds3_logit", "std"), \
                "interm_div requires a router type that can fold the compensation into the routing weights"
            if router_type != "std":
                routed_scaling_factor = (routed_scaling_factor if routed_scaling_factor is not None else 1.0) * interm_div
        self.activation_fn = activation_fn
        self.intermediate_size = intermediate_size
        self.intermediate_size_padded = (intermediate_size + 127) // 128 * 128
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.f_threshold = min(self.num_experts // self.num_experts_per_tok, 4)
        self.num_local_experts = num_local_experts if num_local_experts is not None else num_experts
        self.hidden_size = hidden_size
        # Latent MoE (Nemotron-3 Super): the routed experts run at latent_size, between a
        # projection of the block input down to that width and a projection of the routed sum
        # back up. The router and the shared experts see the full-width block input
        self.latent_size = latent_size
        self.expert_size = latent_size or hidden_size
        self.router_type = router_type
        self.act_limit = act_limit
        # Second activation parameter (swiglu_softcap: act_limit caps the gate's linear factor, act_limit2 the
        # up projection)
        self.act_limit2 = act_limit2
        self.alt_residual_channel = alt_residual_channel

        self.routing_first = routing_first
        self.routing_last = routing_last
        self.routing_device = routing_device
        self.has_shared_experts = shared_experts is not None
        self.shared_tp_owner = None
        self.shared_tp_replicated = False
        self.routed_tp_owner = None

        self.routed_scaling_factor = routed_scaling_factor
        self.n_group = n_group
        self.topk_group = topk_group

        assert out_dtype in (torch.float, None), \
            f"BlockSparseMLP output dtype must be float"

        assert shared_experts is None or shared_experts.out_dtype in (torch.float, None), \
            f"Shared experts output dtype must be float"

        assert num_experts_per_tok <= TEMP_ROWS_GRAPH, \
            f"Too many experts per token, max supported is {TEMP_ROWS_GRAPH}"

        if routing_gate is None and key_routing_gate is None:
            self.routing_gate = None
        elif routing_gate is None:
            self.routing_gate = Linear(
                config = config,
                key = f"{key}.{key_routing_gate}",
                in_features = hidden_size,
                out_features = num_experts,
                qmap = None,
                out_dtype = torch.half,
                pad_to = 1,
            )
            self.register_submodule(self.routing_gate)
        else:
            self.routing_gate = routing_gate
            self.register_submodule(self.routing_gate)

        if shared_gate is None and key_shared_gate is None:
            self.shared_gate = None
        elif shared_gate is None:
            self.shared_gate = Linear(
                config = config,
                key = f"{key}.{key_shared_gate}",
                in_features = hidden_size,
                out_features = 1,
                qmap = None,
                out_dtype = torch.float,
                pad_to = 1,
            )
            self.register_submodule(self.shared_gate)
        else:
            self.shared_gate = shared_gate
            self.register_submodule(self.shared_gate)

        if latent_in is None and key_latent_in is None:
            assert latent_size is None, "latent_size requires the latent projection keys"
            self.latent_in = None
            self.latent_out = None
        else:
            assert latent_size, "latent projections require latent_size"
            # The down projection shares the block input (and its Hessian) with the shared
            # experts; the up projection's input is the routed sum
            self.latent_in = latent_in if latent_in is not None else Linear(
                config = config,
                key = f"{key}.{key_latent_in}",
                in_features = hidden_size,
                out_features = latent_size,
                qmap = qmap + ".input" if qmap else None,
                out_dtype = torch.half,
                select_hq_bits = latent_hq_bits,
                qgroup = key + ".latent",
                qbits_key = qbits_key,
            )
            self.latent_out = latent_out if latent_out is not None else Linear(
                config = config,
                key = f"{key}.{key_latent_out}",
                in_features = latent_size,
                out_features = hidden_size,
                qmap = qmap + ".latent_out" if qmap else None,
                out_dtype = torch.float,
                select_hq_bits = latent_hq_bits,
                qgroup = key + ".latent",
                qbits_key = qbits_key,
            )
            self.register_submodule(self.latent_in)
            self.register_submodule(self.latent_out)

        # Non-gated experts (NemotronH: up/down with relu2). Gateless relu2 rides every quantized
        # fast path (relu(u) * u = relu2(u): the BC graphs and mgemm loops skip the gate GEMM, the
        # fused kernel synthesizes the gate lane, the batched reconstruct tier and the CPU worker
        # take up/down only); other gateless activations run the dense per-expert path
        self.gated = (
            key_gate is not None or key_gate_split is not None or key_gate_up_split is not None or
            (gates is not None and len(gates) > 0)
        )

        if gates is not None:
            assert ups is not None and (not self.gated or len(ups) == len(gates))
            assert downs is not None and len(downs) == len(ups)
            self.num_slices = len(ups)
            self.gates = gates
            self.ups = ups
            self.downs = downs

        else:
            self.gates = []
            self.ups = []
            self.downs = []

            # The experts' input is the block input, or the latent projection of it (a
            # different activation, so a different Hessian) in a latent MoE
            expert_qmap = (qmap + (".latent" if latent_size else ".input")) if qmap else None
            for idx in range(self.num_local_experts):

                fkey_gate, fkey_up, fkey_down = (
                    f"{key}.{key_gate_up_split}" if key_gate_up_split else
                    f"{key}.{key_gate_split}" if key_gate_split else
                    None,
                    f"{key}.{key_gate_up_split}" if key_gate_up_split else
                    f"{key}.{key_up_split}" if key_up_split else
                    None,
                    f"{key}.{key_down_split}" if key_down_split else
                    None
                )

                gate = None if not self.gated else Linear(
                    config = config,
                    key = f"{key}.{key_gate}".replace("{expert_idx}", str(idx)),
                    fkey = fkey_gate,
                    fidx = idx,
                    frange = (0, intermediate_size) if key_gate_up_split else None,
                    finterleaved = gate_up_interleaved,
                    in_features = self.expert_size,
                    out_features = intermediate_size,
                    qmap = expert_qmap,
                    out_dtype = self.interm_dtype,
                    transposed_load = transposed_load,
                    transpose_fused_weights = transpose_fused_weights,
                    ftranspose_after_load = ftranspose_after_load,
                    frange_dim = frange_dim,
                    qgroup = key + ".block_gud",
                    qbits_key = qbits_key,
                )
                up = Linear(
                    config = config,
                    key = f"{key}.{key_up}".replace("{expert_idx}", str(idx)),
                    fkey = fkey_up,
                    fidx = idx,
                    frange = (intermediate_size, intermediate_size * 2) if key_gate_up_split else None,
                    finterleaved = gate_up_interleaved,
                    in_features = self.expert_size,
                    out_features = intermediate_size,
                    qmap = expert_qmap,
                    out_dtype = self.interm_dtype,
                    transposed_load = transposed_load,
                    transpose_fused_weights = transpose_fused_weights,
                    ftranspose_after_load = ftranspose_after_load,
                    frange_dim = frange_dim,
                    qgroup = key + ".block_gud",
                    qbits_key = qbits_key,
                    weight_scale = 1.0 / interm_div,
                )
                down = Linear(
                    config = config,
                    key = f"{key}.{key_down}".replace("{expert_idx}", str(idx)),
                    fkey = fkey_down,
                    fidx = idx,
                    in_features = intermediate_size,
                    out_features = self.expert_size,
                    qmap = qmap + f".{idx}.down" if qmap else None,
                    out_dtype = torch.float,
                    allow_input_padding = True,
                    transposed_load = transposed_load,
                    transpose_fused_weights = transpose_fused_weights,
                    ftranspose_after_load = ftranspose_after_load,
                    # The input dim pads to match the gate/up padded output width; padded output
                    # columns (zeros, or quantization noise over zero weights) are trimmed
                    trim_padded_out = True,
                    qgroup = key + ".block_gud",
                    qbits_key = qbits_key,
                )

                self.ups.append(up)
                if gate is not None:
                    self.gates.append(gate)
                self.downs.append(down)

                self.register_submodule(up)
                self.register_submodule(gate)
                self.register_submodule(down)

        if self.gated:
            self.gateless_act = None
            match activation_fn:
                case "silu":
                    self.activation_fn_call = ext.silu_mul
                    self.activation_fn_idx = 0
                case "gelu":
                    self.activation_fn_call = ext.gelu_mul
                    self.activation_fn_idx = 1
                case "swiglu_oai":
                    self.activation_fn_call = ext.silu_oai_mul
                    self.activation_fn_idx = 3
                case "relu2":
                    self.activation_fn_call = ext.relu2_mul
                    self.activation_fn_idx = 2
                case "swiglu_softcap":
                    self.activation_fn_call = self._swiglu_softcap_mul
                    self.activation_fn_idx = 5      # MOE_ACT_SOFTCAP
                case _:
                    raise ValueError(f"Unknown activation function {activation_fn}")
        else:
            # Gateless relu2 rides the gated fast paths via relu(u) * u = relu2(u): the act call
            # sites pass (u, u, a) and the fused MoE kernel's MOE_ACT_RELU2_NOGATE synthesizes
            # the gate lane from u. Gateless clamped_relu2 uses ext.clamped_relu2_mul (unary on
            # first arg) and MOE_ACT_CLAMPED_RELU2_NOGATE (6).
            if activation_fn == "relu2":
                self.activation_fn_call = ext.relu_mul
                self.activation_fn_idx = 2
            elif activation_fn == "clamped_relu2":
                if not self.act_limit:
                    self.act_limit = 16.0
                self.activation_fn_call = ext.clamped_relu2_mul
                self.activation_fn_idx = 6
            else:
                self.activation_fn_call = None
                self.activation_fn_idx = -1
            match activation_fn:
                case "silu": self.gateless_act = F.silu
                case "gelu": self.gateless_act = lambda x: F.gelu(x, approximate = "tanh")
                case "relu2": self.gateless_act = lambda x: torch.square(F.relu(x))
                case "clamped_relu2":
                    c = float(act_limit) if act_limit else 16.0
                    self.gateless_act = lambda x, _c = c: torch.square(F.relu(_c * torch.tanh(x.float() / _c))).to(x.dtype)
                case _:
                    raise ValueError(f"Unknown gateless activation function {activation_fn}")

        self.is_quantized = False
        self.support_fused = False
        self.support_quant_paths = False
        self.multi_gate = None
        self.multi_up = None
        self.multi_down = None

        self.routing_cfg = None
        self._router_lora_cfg = None
        self.experts_cfg = None

        # Persistent broadcast targets for TP ranks without the router (see forward)
        self.bcast_sel_bsz1 = None
        self.bcast_weights_bsz1 = None

        self.e_score_correction_bias = None
        self.e_score_correction_bias_key = key_e_score_bias
        self.e_score_bias_vl = None
        self.e_score_bias_vl_key = key_e_score_bias_vl
        self.tid2eid = None
        self.tid2eid_key = key_tid2eid
        self.per_expert_scale = None
        self.per_expert_scale_key = key_per_expert_scale

        self.shared_experts = shared_experts
        if shared_experts is not None:
            self.register_submodule(shared_experts)

        match router_type:
            case "std": self.routing_fn = routing_std
            case "std_bias": self.routing_fn = routing_std_bias
            case "ds3": self.routing_fn = routing_ds3
            case "ds3_logit": self.routing_fn = routing_ds3_logit
            case "dots": self.routing_fn = routing_dots
            case "sqrtsp": self.routing_fn = routing_sqrtsp
            case "sqrtsp_hash": self.routing_fn = routing_sqrtsp_hash
            case "ernie": self.routing_fn = routing_ernie
            case _: raise ValueError(f"Unknown router type {router_type}")

        self.tp_reduce = False

        self.shared_experts_post_norm = shared_experts_post_norm
        self.router_pre_norm = router_pre_norm
        self.routed_pre_norm = routed_pre_norm
        self.routed_latent_norm = routed_latent_norm
        self.routed_post_norm = routed_post_norm
        self.register_submodule(self.shared_experts_post_norm)
        self.register_submodule(self.router_pre_norm)
        self.register_submodule(self.routed_pre_norm)
        self.register_submodule(self.routed_latent_norm)
        self.register_submodule(self.routed_post_norm)

        self.bc = None
        self.bc_sh_exp = False
        # Runtime LoRA routing, refreshed when an adapter is attached or detached (_lora_refresh)
        self._lora_epoch = -1
        self._experts_lora = self._sh_fused_lora = self._shared_gate_lora = False
        self._router_lora_cfg = None
        self._lora_bank = None
        self._lora_hook_registered = False
        self.bc_routable = None     # see _bc_route_arm
        self.fused_mode_buffers = None
        self.mtile_ok = False
        self.fused_rows = TEMP_ROWS_FUSED
        self.batch_recon = None
        self._cpu_init_state()

    def _swiglu_softcap_mul(self, g: torch.Tensor, u: torch.Tensor, a: torch.Tensor, limit: float):
        """Softcapped SwiGLU (Inkling2): softcap(g) * sigmoid(g) * softcap(u) -> a, softcap(x) = c * tanh(x / c)
        with c = act_limit for the gate and act_limit2 for the up projection. The sigmoid sees the raw gate"""
        ext.softcap_swiglu_mul(g, u, a, limit, self.act_limit2)

    @override
    def optimizer_targets(self):
        g, u, d = [], [], []
        for m in self.gates: g += m.optimizer_targets()
        for m in self.ups: u += m.optimizer_targets()
        for m in self.downs: d += m.optimizer_targets()
        if self.latent_in is not None:
            u = self.latent_in.optimizer_targets() + u
            d = d + self.latent_out.optimizer_targets()
        if self.shared_experts:
            s = self.shared_experts.optimizer_targets()
            return [s, [g + u, d]]
        else:
            return [[g + u, d]]


    def load_local(self, **kwargs):

        # Test if experts can be fused
        num_exl3_tensors = 0
        num_nonexl3_tensors = 0
        for l in self.gates + self.ups + self.downs:
            if l.quant_type == "exl3":
                num_exl3_tensors += 1
            else:
                num_nonexl3_tensors += 1
        if num_exl3_tensors and num_nonexl3_tensors:
            print(f" !! Warning, partially quantized block-sparse MLP layer: {self.key}")
        self.is_quantized = (num_exl3_tensors > 0 and num_nonexl3_tensors == 0)

        # MultiLinear stores one bitrate and codebook per projection, so both must match across its experts.
        uniform_k = self.is_quantized and all(
            len({(l.inner.K, l.inner.mcg, l.inner.mul1) for l in group}) <= 1
            for group in (self.gates, self.ups, self.downs)
        )

        # The quantized fast paths (mgemm/BC/fused kernels) don't yet support per-expert biases,
        # activations other than silu/gelu (or gateless relu2/clamped_relu2), or trimmed (padded) down
        # projections; configurations with any of those run every batch size through the dense
        # per-expert path, which handles all of them (gpt-oss)
        self.support_quant_paths = (
            uniform_k and
            (self.activation_fn in ("silu", "gelu", "swiglu_softcap") if self.gated
             else self.activation_fn in ("relu2", "clamped_relu2")) and
            all(l.inner.bias is None for l in self.gates + self.ups + self.downs) and
            all(not l.trim_padded_out or l.out_features == l.out_features_unpadded for l in self.downs)
        )

        # The fused bsz<=MAX_BSZN kernels (BC_BlockSparseMLP.run_bszN) additionally support
        # the gpt-oss activation, per-expert biases (all-or-nothing per projection) and padded
        # dims (input zero-padded and output trimmed in the kernel); the dense per-expert path
        # covers those configurations for every other batch shape
        def _uniform_bias(ls):
            has = [l.inner.bias is not None for l in ls]
            return all(has) or not any(has)
        self.support_bc_bszn = (
            uniform_k and
            (self.activation_fn in ("silu", "gelu", "swiglu_oai", "swiglu_softcap") if self.gated
             else self.activation_fn in ("relu2", "clamped_relu2")) and
            _uniform_bias(self.gates) and _uniform_bias(self.ups) and _uniform_bias(self.downs) and
            not self.config.infer_params.no_reconstruct
        )

        # Make fused modules (only used by the quantized fast paths). Gateless experts have no
        # gate MultiLinear; the up module doubles as a placeholder wherever the fast paths want
        # gate pointer tables (never dereferenced, the gate GEMMs are skipped)
        if (self.support_quant_paths or self.support_bc_bszn) and not self.config.infer_params.no_reconstruct:
            self.multi_gate = MultiLinear(self.device, self.gates, allow_bias = True) if self.gated else None
            self.multi_up = MultiLinear(self.device, self.ups, allow_bias = True)
            self.multi_down = MultiLinear(self.device, self.downs, allow_bias = True)

            # Enable fully fused kernel if possible (uniform mcg or mul1 codebook across gate/up/down,
            # and an activation the fused kernel implements)
            cbs = (
                self.multi_gate.q_cb() if self.gated else self.multi_up.q_cb(),
                self.multi_up.q_cb(),
                self.multi_down.q_cb(),
            )
            self.support_fused = (
                cbs[0] == cbs[1] == cbs[2] and cbs[0] in ((True, False), (False, True)) and
                self.support_quant_paths
            )

        # Temp buffers for graph, dq and fused-bsz1 paths
        numex = self.num_experts_per_tok
        H = self.expert_size
        # The gate/up input width and the down output width are the (possibly 128-padded)
        # quantized dims; both equal H for aligned models
        Hi = self.ups[0].in_features
        Ho = self.downs[0].out_features
        I = self.intermediate_size_padded
        device = self.device

        # bszn_rows bounds the fused bsz 1..MAX_BSZN path (BC_BlockSparseMLP.run_bszN, one
        # slot per (token, expert) pick); buffers grow to whichever of that or the single-expert
        # graph loop's TEMP_ROWS_GRAPH requirement is larger, sharing the one cache entry per name
        # (g_tensor_cache is exact-shape-keyed and never evicts -- growing a differently-shaped
        # second entry under the same name would silently double memory forever)
        bszn_rows = self._bszn_cap() * numex

        temp_hidden = g_tensor_cache.get(device, (max(TEMP_ROWS_GRAPH * 2, bszn_rows), Hi), torch.half, "moe1_temp_hidden")
        temp_interm = g_tensor_cache.get(device, (max(TEMP_ROWS_GRAPH * 2, 2 * bszn_rows), I), self.interm_dtype, "moe1_temp_interm")
        temp_activa = g_tensor_cache.get(device, (max(TEMP_ROWS_GRAPH, bszn_rows), I), torch.half, "moe1_temp_activa")
        temp_output = g_tensor_cache.get(device, (max(TEMP_ROWS_GRAPH, bszn_rows), Ho), torch.float, "moe1_temp_output")

        yh = temp_hidden[:bszn_rows].view(bszn_rows, 1, Hi)
        interm_g = temp_interm[:bszn_rows].view(bszn_rows, 1, I)
        interm_u = temp_interm[bszn_rows:bszn_rows*2].view(bszn_rows, 1, I)
        interm_a = temp_activa[:bszn_rows].view(bszn_rows, 1, I)
        yh2 = temp_hidden
        interm_gu = temp_interm
        interm_a2 = temp_activa
        out_d = temp_output[:bszn_rows].view(bszn_rows, 1, Ho)
        out_d2 = temp_output

        # Completion counters + expert-run table of the fused decode kernels
        # (BC_BlockSparseMLP.run_bszN): the kernels reset each other's counters for the next
        # call, so they only need zeroing once
        coop_ctr = g_tensor_cache.get(device, (bszn_rows * (I // 128) + MAX_BSZN * (Ho // 128) + 2 * bszn_rows + 3,), torch.int, "moe1_coop_ctr")
        coop_ctr.zero_()
        # Rotated up-projection input per slot for the fused kernels at bsz > 1 (yh holds the gate's)
        had_u = g_tensor_cache.get(device, (bszn_rows, Hi), torch.half, "moe1_temp_hidden_u")

        # Expert interval for split module (-1, -1) indicate no split
        mine, maxe = self.routing_first, self.routing_last
        if mine is None or maxe - mine == self.num_experts:
            mine, maxe = -1, -1

        # Routed sum of the fused decode path, one exact-width row per token (the kernel trims the
        # padded down width on the way out)
        out_bszn = g_tensor_cache.get(device, (MAX_BSZN, H), torch.float, "moe1_out_bszn")

        cfg = ExpertsCFG(
            yh = yh,
            interm_g = interm_g,
            interm_u = interm_u,
            interm_a = interm_a,
            out_d = out_d,
            out_d2 = out_d2,
            min_expert = mine,
            max_expert = maxe,
            out_bszn = out_bszn,
        )
        self.experts_cfg = cfg

        if (self.support_quant_paths or self.support_bc_bszn) \
                and not self.config.infer_params.no_reconstruct:

            # Embed bound classes for shared experts and shared gate
            sh_exp_bc = None
            sh_exp_t = None
            sh_gate_bc = None
            self.bc_sh_exp = False
            if (
                self.shared_experts
                and isinstance(self.shared_experts, GatedMLP)
                and self.shared_experts.bc is not None
                and self.shared_experts_post_norm is None   # TODO: embed post_norm in BC
                and not self.alt_residual_channel  # TODO: allow residual channel switching in BC (Gemma4)
                and self.latent_in is None  # the graph would merge the shared output at the latent width
            ):
                self.bc_sh_exp = True
                sh_exp_bc = self.shared_experts.bc
                sh_exp_t = torch.empty((1, MAX_BSZN, self.hidden_size), dtype = torch.float, device = self.device)
                if self.shared_gate:
                    assert self.shared_gate.quant_type == "fp16"
                    sh_gate_bc = self.shared_gate.inner.bc

            # Pointer lists for fused modes. Gateless experts reuse the up tables as gate
            # placeholders: valid memory for the (uniform) table loads, never dereferenced
            u_trellis_ptr = torch.tensor([l.inner.trellis.data_ptr() for l in self.ups])
            u_suh_ptr = torch.tensor([l.inner.suh.data_ptr() for l in self.ups])
            u_svh_ptr = torch.tensor([l.inner.svh.data_ptr() for l in self.ups])
            if self.gated:
                g_trellis_ptr = torch.tensor([l.inner.trellis.data_ptr() for l in self.gates])
                g_suh_ptr = torch.tensor([l.inner.suh.data_ptr() for l in self.gates])
                g_svh_ptr = torch.tensor([l.inner.svh.data_ptr() for l in self.gates])
            else:
                g_trellis_ptr, g_suh_ptr, g_svh_ptr = u_trellis_ptr, u_suh_ptr, u_svh_ptr
            gu_trellis_ptr = torch.stack((g_trellis_ptr, u_trellis_ptr), dim = 0).T.contiguous().to(self.device)
            gu_suh_ptr = torch.stack((g_suh_ptr, u_suh_ptr), dim = 0).T.contiguous().to(self.device)
            gu_svh_ptr = torch.stack((g_svh_ptr, u_svh_ptr), dim = 0).T.contiguous().to(self.device)

            dq_temp_up = g_tensor_cache.get(device, (Hi, I), torch.half, "dq_temp")
            dq_temp_down = dq_temp_up.view(I, Ho)

            # Per-expert bias pointer tables for the fused decode path
            def _bias_ptrs(ls):
                if ls[0].inner.bias is None:
                    return None
                return torch.tensor([l.inner.bias.data_ptr() for l in ls],
                                    dtype = torch.long, device = device)
            gate_bias_ptrs = _bias_ptrs(self.gates) if self.gated else None
            up_bias_ptrs = _bias_ptrs(self.ups)
            down_bias_ptrs = _bias_ptrs(self.downs)

            # Bound class for the fused-decode, graph and dq paths (gateless: the up module stands in
            # for the unused gate pointer args, and the gates list is empty)
            multi_gate = self.multi_gate if self.gated else self.multi_up
            self.bc = ext.BC_BlockSparseMLP(
                yh2,
                cfg.yh,
                interm_gu,
                cfg.interm_g,
                cfg.interm_u,
                cfg.interm_a,
                interm_a2,
                cfg.out_d,
                cfg.out_d2,
                sh_exp_t,
                coop_ctr,
                had_u,
                dq_temp_up,
                dq_temp_down,
                cfg.min_expert,
                cfg.max_expert,
                multi_gate.ptrs_trellis,
                multi_gate.ptrs_suh,
                multi_gate.ptrs_svh,
                multi_gate.K,
                multi_gate.mcg,
                multi_gate.mul1,
                self.multi_up.ptrs_trellis,
                self.multi_up.ptrs_suh,
                self.multi_up.ptrs_svh,
                self.multi_up.K,
                self.multi_up.mcg,
                self.multi_up.mul1,
                self.multi_down.ptrs_trellis,
                self.multi_down.ptrs_suh,
                self.multi_down.ptrs_svh,
                self.multi_down.K,
                self.multi_down.mcg,
                self.multi_down.mul1,
                self.activation_fn == "silu",
                self.activation_fn == "gelu",
                self.activation_fn == "swiglu_oai",
                sh_exp_bc,
                sh_gate_bc,
                self.act_limit,
                [x.inner.bc for x in self.gates],
                [x.inner.bc for x in self.ups],
                [x.inner.bc for x in self.downs],
                gu_trellis_ptr,
                gu_suh_ptr,
                gu_svh_ptr,
                cfg.out_bszn,
                gate_bias_ptrs,
                up_bias_ptrs,
                down_bias_ptrs,
                act_relu2 = self.activation_fn == "relu2",
                sh_coop = self.shared_coop_ok(),
                act_softcap = self.activation_fn == "swiglu_softcap",
                act_limit2 = self.act_limit2,
                act_clamped_relu2 = self.activation_fn == "clamped_relu2",
            )

            # Larger buffers for fused path, if supported. Wide row tiles (32 / 64 rows, separate
            # N = 128 kernel instances) exist for the mul1 codebook; with them the fused tier's
            # row capacity rises to FUSED_ROWS_WIDE. Dims that are multiples of 256 keep the
            # N = 256 instance for the <= 16-row launch only (it is the faster 16-row tiling)
            if self.support_fused:
                self.mtile_ok = MTILE and bool(self.multi_up.mul1)
                self.fused_rows = FUSED_ROWS_WIDE if self.mtile_ok else TEMP_ROWS_FUSED
                R = self.fused_rows
                C = ext.exl3_moe_max_concurrency(torch.device(device).index)
                self.fused_mode_buffers = FusedBuffers(
                    temp_state_g = g_tensor_cache.get(device, (C, R, H), torch.half, "moe2_temp_state_g"),
                    temp_state_u = g_tensor_cache.get(device, (C, R, H), torch.half, "moe2_temp_state_u"),
                    temp_intermediate_g = g_tensor_cache.get(device, (C, R, I), torch.half, "moe2_temp_intermediate_g"),
                    temp_intermediate_u = g_tensor_cache.get(device, (C, R, I), torch.half, "moe2_temp_intermediate_u"),
                )
                self.f_threshold = min(self.num_experts // self.num_experts_per_tok, 4)


    def load_routing(self, **kwargs):

        per_expert_scale = self.per_expert_scale
        if self.interm_div != 1.0 and self.router_type == "std":
            # std routing has no scaling factor; fold the interm_div compensation into the
            # per-expert scale, which routing_std applies after top-k normalization. Both the
            # GPU and CPU-offload load paths come through here. The folded scale only goes to the
            # routing config: self.per_expert_scale stays the checkpoint tensor, which is what
            # get_tensors and the TP export hand on
            if per_expert_scale is None:
                per_expert_scale = torch.full(
                    (self.num_experts,), self.interm_div, dtype = torch.bfloat16, device = self.device)
            else:
                per_expert_scale = (per_expert_scale.float() * self.interm_div).to(torch.bfloat16)

        router_logits_bsz1 = torch.empty((1, self.num_experts), dtype = self.router_dtype, device = self.device)
        routing_weights_bsz1 = torch.empty((1, self.num_experts_per_tok), dtype = torch.half, device = self.device)
        selected_experts_bsz1 = torch.empty((1, self.num_experts_per_tok), dtype = torch.long, device = self.device)

        self.routing_cfg = RoutingCFG(
            gate_tensor = self.routing_gate.inner.weight,
            router_bias = getattr(self.routing_gate.inner, "bias", None),
            gate_tensor_t = None,  # created lazily on first bsz-1 call (weights may be deferred here)
            num_experts = self.num_experts,
            num_experts_per_tok = self.num_experts_per_tok,
            router_logits_bsz1 = router_logits_bsz1,
            routing_weights_bsz1 = routing_weights_bsz1,
            selected_experts_bsz1 = selected_experts_bsz1,
            e_score_correction_bias = self.e_score_correction_bias,
            e_score_bias_h = None,
            tid2eid = self.tid2eid,
            e_score_bias_vl = self.e_score_bias_vl,
            routed_scaling_factor = self.routed_scaling_factor,
            n_group = self.n_group,
            topk_group = self.topk_group,
            per_expert_scale = per_expert_scale,
            logits_dtype = self.router_dtype,
        )


    @override
    def capture_pass_experts(self, selected_experts: torch.Tensor, routing_weights: torch.Tensor, capture_qmaps):
        """All-experts calibration pass limited to the experts whose down-projection Hessians the
        current capture pass accumulates (the converter splits a module's capture into passes when
        the per-expert Hessians do not fit beside the weights). Every row holds every expert, so
        filtering by expert id keeps the selection rectangular. The shared up/gate Hessian is fed
        by the first expert alone, so a pass without any of this module's experts runs expert 0"""
        if len(self.downs) != self.num_experts:
            return selected_experts, routing_weights
        # Latent MoE: the pass that captures latent_out needs the complete routed sum across all experts
        if self.latent_out is not None and self.latent_out.qmap and self.latent_out.qmap in capture_qmaps:
            return selected_experts, routing_weights
        keep = [i for i, down in enumerate(self.downs) if down.qmap in capture_qmaps]
        if len(keep) == self.num_experts:
            return selected_experts, routing_weights
        if not keep:
            keep = [0]
        mask = (selected_experts.unsqueeze(-1) == torch.tensor(keep, device = selected_experts.device)).any(-1)
        return (
            selected_experts[mask].view(selected_experts.shape[0], len(keep)),
            routing_weights[mask].view(routing_weights.shape[0], len(keep)),
        )


    def _load_tid2eid(self):
        if not self.tid2eid_key:
            return
        tid2eid = self.config.stc.get_tensor(
            f"{self.key}.{self.tid2eid_key}",
            self.device,
            no_defer = True,
        )
        # The table's values become expert indices in the routing kernels (issue #526): a
        # checkpoint tensor with a non-integer dtype or out-of-range id must fail here, not in the kernel
        if tid2eid.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError(f"{self.key}.{self.tid2eid_key}: expected integer dtype, got {tid2eid.dtype}")
        if tid2eid.numel():
            lo, hi = int(tid2eid.min()), int(tid2eid.max())
            if lo < 0 or hi >= self.num_experts:
                raise ValueError(f"{self.key}.{self.tid2eid_key}: expert ids span [{lo}, {hi}], "
                                 f"outside the {self.num_experts} routed experts")
        self.tid2eid = tid2eid


    def load(self, device: torch.Device, **kwargs):
        # CPU expert offload (see block_sparse_mlp_cpu.py): a whole-layer claim replaces the
        # GPU load entirely; a split registration shrinks the module to its GPU slice first
        if self.cpu_maybe_offload_load(device, **kwargs):
            return
        self.cpu_maybe_split_load(device, **kwargs)
        if self.cpu_split_permuted():
            # cpu_post_load below permutes the router gate before a deferred fill would land
            # in it, so the gate alone loads eagerly
            self.device = device
            for module in self.modules:
                if module is self.routing_gate:
                    with self.config.stc.eager_load():
                        module.load(device, **kwargs)
                else:
                    module.load(device, **kwargs)
        else:
            super().load(device, **kwargs)

        if self.e_score_correction_bias_key:
            for k in [self.e_score_correction_bias_key, "gate.e_score_correction_bias"]:
                esb = self.config.stc.get_tensor(
                    f"{self.key}.{k}",
                    self.device,
                    optional = True,
                    allow_bf16 = True,
                    no_defer = True,
                )
                if esb is not None:
                    self.e_score_correction_bias = esb if esb.dtype == torch.half else esb.float()
                    break
        if self.e_score_bias_vl_key:
            esb_vl = self.config.stc.get_tensor(
                f"{self.key}.{self.e_score_bias_vl_key}",
                self.device,
                optional = True,
                allow_bf16 = True,
                no_defer = True,
            )
            self.e_score_bias_vl = esb_vl.float() if esb_vl is not None else None
        self._load_tid2eid()
        if self.per_expert_scale_key:
            # no_defer: read right below, by the split permutation and the interm_div fold
            self.per_expert_scale = self.config.stc.get_tensor(
                f"{self.key}.{self.per_expert_scale_key}",
                self.device,
                optional = True,
                allow_bf16 = True,
                no_defer = True,
            )
        if device is not None and torch.device(device).type == "cuda":
            self.cpu_post_load()
            self.load_local(**kwargs)
            self.load_routing(**kwargs)


    def _batch_recon_layer(self, y):
        """Per-module batched reconstruct state (moe_batch_recon.BatchReconLayer), built on
        first use; None when the module's configuration isn't covered (same conditions as the
        DQ path plus unpadded hidden dims; fp32 intermediates as in the DQ path are supported)"""
        if self.batch_recon is False:
            return None
        if self.batch_recon is None:
            ok = (
                BATCH_RECON and self.bc is not None and self.support_quant_paths and
                self.interm_dtype in (torch.half, None, torch.float) and self.multi_up is not None and
                self.multi_up.in_features == y.shape[1] and
                self.multi_down.out_features == y.shape[1] and
                self.multi_down.in_features == self.multi_up.out_features
            )
            if not ok:
                self.batch_recon = False
                return None
            from .moe_batch_recon import BatchReconLayer
            mg, mu, md = self.multi_gate, self.multi_up, self.multi_down
            scales = {p: ([l.inner.suh for l in m.linears], [l.inner.svh for l in m.linears])
                      for p, m in (("g", mg), ("u", mu), ("d", md)) if m is not None}
            self.batch_recon = BatchReconLayer(
                (mg.in_features, mg.out_features, mg.K) if mg is not None else None,
                (mu.in_features, mu.out_features, mu.K),
                (md.in_features, md.out_features, md.K),
                mg.q_cb() if mg is not None else None, mu.q_cb(), md.q_cb(),
                self.activation_fn, self.act_limit, self.device, scales,
                interm_fp32 = self.interm_dtype != torch.half, act_limit2 = self.act_limit2)
            self.batch_recon.set_static_pointers(
                mg.ptrs_trellis if mg is not None else None, mu.ptrs_trellis, md.ptrs_trellis)
        return self.batch_recon

    def prefill_worst_case_parts(self, rows: int, assignments: int) -> tuple[int, int]:
        """Upper bound on the GPU-expert prefill transients of a `rows`-token chunk with
        `assignments` routed rows landing on GPU-resident experts, as (fixed, variable) bytes:
        the fp32 accumulator, the output state and the deterministic slot scratch (every
        assignment slotted, padded) live for the whole call; the larger of one
        batched-reconstruct group and the per-expert dequant path with every row on one expert
        is the working set on top. The autosplit measuring forward routes a dummy state, so
        what it sees of these depends on that routing; the loader takes this bound instead
        (autosplit_extra_measure)"""
        if self.cpu_offload or self.multi_up is None:
            return 0, 0
        h = self.expert_size
        recon = self._batch_recon_layer(torch.empty((1, h), dtype = torch.half, device = self.device))
        recon_dims = (recon.dims_g, recon.dims_u, recon.dims_d, recon.interm_fp32) if recon is not None else None
        return self._prefill_bound(rows, assignments, self.intermediate_size_padded, recon_dims)

    def _prefill_bound(self, rows: int, assignments: int, interm: int, recon_dims: tuple | None,
                       fused_rows: int | None = None) -> tuple[int, int]:
        """Shape-only core of prefill_worst_case_parts: `interm` is the (padded) intermediate width
        of the local experts and recon_dims the batched tier's (dims_g, dims_u, dims_d, interm_fp32),
        or None if the layer has no batched tier"""
        h = self.expert_size
        fixed = (rows + 1) * h * 4 + rows * h * 2
        if FUSED_DET:
            slot_cap = int(assignments * PAD_MAX) + 1
            if _moe_sub_chunk > 0:
                f_rows = self.fused_rows if fused_rows is None else fused_rows
                fused_cap = min(assignments, (self.num_local_experts or self.num_experts) * f_rows)
                slot_cap = min(slot_cap, max(RECON_ROWS, fused_cap) + 1)
            fixed += slot_cap * h * 4
        r = min(rows, assignments)
        if _moe_sub_chunk > 0:
            r = min(r, _moe_sub_chunk)
        isz = (self.interm_dtype or torch.float).itemsize
        per_expert = r * (2 * interm * isz + 2 * h * 2 + h * 4)
        if self.interm_dtype != torch.half:
            per_expert += r * interm * 2
        batched = worst_case_bytes(*recon_dims, assignments, slot_mode = FUSED_DET) if recon_dims is not None else 0
        return fixed, max(per_expert, batched)

    def autosplit_prepare(self, params):
        """Autosplit loader hook, before the measuring window: the worst-case computation below
        creates the CPU-offload host's per-device stream state and this layer's tier tables as
        a side effect, so running it here makes them resident memory rather than transient"""
        if os.environ.get("EXL3_AUTOSPLIT_WORSTCASE", "1") == "0":
            return
        rows = (params.get("batch_shape") or (1, 0))[1]
        if rows and self.device is not None and self.device.type == "cuda":
            self._autosplit_worst_case(rows)

    def autosplit_extra_measure(self, params):
        """Autosplit loader hook: allocate (and drop) the worst-case prefill transient so the
        device keeps headroom for it (the measuring forward skips the CPU path)"""
        if os.environ.get("EXL3_AUTOSPLIT_WORSTCASE", "1") == "0":
            return
        rows = getattr(self, "_measure_rows", 0)
        if not rows or self.device is None or self.device.type != "cuda":
            return
        total = self._autosplit_worst_case(rows)
        if total > 0:
            t = torch.empty((total,), dtype = torch.uint8, device = self.device)
            del t

    def _autosplit_worst_case(self, rows: int) -> int:
        """Upper bound on this layer's prefill transient for a `rows`-token chunk, in bytes"""
        A = rows * self.num_experts_per_tok
        host = getattr(self, "cpu_host", None)
        if host is not None and getattr(self, "cpu_layer_idx", None) is not None:
            # Split layers: the assignments divide between GPU-resident and CPU-resident
            # experts. Both sides' whole-call buffers live at once; the CPU side's group
            # working set is freed before the GPU side allocates its own. Take the worst split
            total = 0
            for a in (A * i // 4 for i in range(5)):
                gf, gv = self.prefill_worst_case_parts(rows, a)
                cf, cv = host.prefill_worst_case_parts(self.cpu_layer_idx, rows, self.device, A - a)
                total = max(total, gf + cf + max(gv, cv))
        else:
            total = sum(self.prefill_worst_case_parts(rows, A))
        return total

    @staticmethod
    def _fused_order(counts, lo: int, hi: int, device) -> torch.Tensor:
        """Processing order for a fused launch over the experts with lo <= rows <= hi: largest first. The
        widest row tile holds 64 rows and an expert costs about as much per tile as a full one, so this
        launch's experts differ severalfold in cost, and groups drawing them in index order finish far apart"""
        import numpy as np
        c = np.asarray(counts)
        sel = np.nonzero((c >= lo) & (c <= hi))[0]
        order = sel[np.argsort(-c[sel], kind = "stable")].astype(np.int32)
        return host_to_device(torch.from_numpy(order), device)

    def _run_batch_recon(self, recon, y, fhs_ext, token_sorted, weight_sorted, expert_count_list, groups,
                         scratch = None, tables = None):
        """Run the planned groups through the batched reconstruct tier. With a slot scratch each
        group's down projection lands in its slots (summed later by exl3_moe_gather); otherwise
        each group accumulates into fhs_ext (rows + 1, the last row a padding sink). Returns the
        set of experts handled."""
        rows = y.shape[0]
        if scratch is not None:
            # Slot mode: exl3_moe_rows handles padded zeros directly and exl3_moe_gather applies weights,
            # so no sentinel-extended copies of y / token_sorted / weight_sorted are needed
            y_ext = y if y.is_contiguous() else y.contiguous()
            tok_ext = token_sorted
            w_ext = weight_sorted
        else:
            # exl3_moe_rows only reads valid [0, rows) indices (zeros padded rows itself)
            y_ext = y if y.is_contiguous() else y.contiguous()
            tok_ext = torch.cat([token_sorted, torch.full((1,), rows, dtype = token_sorted.dtype, device = y.device)])
            w_ext = torch.cat([weight_sorted.half(), torch.zeros((1,), dtype = torch.half, device = y.device)])
        starts = [0]
        for c in expert_count_list:
            starts.append(starts[-1] + c)
        layer_meta = recon.pack_groups_meta(groups, starts, expert_count_list)
        handled = set()
        slot = None
        if scratch is not None:
            # groups were laid out after the fused slots, in plan order, each as recon.layout gives it
            slot = sum(c for c in expert_count_list[:self.num_local_experts or self.num_experts]
                       if 0 < c <= self.fused_rows) if self.fused_mode_buffers is not None else 0
        off = 0
        for grp in groups:
            B = len(grp)
            out_slab = None
            if scratch is not None:
                rows_g = recon.layout([expert_count_list[e] for e in grp])[1]
                out_slab = scratch[slot : slot + rows_g]
                slot += rows_g
            recon.run_group(
                y_ext, fhs_ext, tok_ext, w_ext,
                grp, [starts[e] for e in grp], [expert_count_list[e] for e in grp],
                out_slab = out_slab, meta_d = layer_meta[:, off : off + B])
            off += B
            handled.update(grp)
        return handled

    @override
    def unload(self):
        self.cpu_unload()
        self.bc = None
        self.bc_routable = None
        self.fused_mode_buffers = None
        self.batch_recon = None
        if self.multi_gate is not None:
            self.multi_gate.unload()
            self.multi_gate = None
        if self.multi_up is not None:
            self.multi_up.unload()
            self.multi_up = None
        if self.multi_down is not None:
            self.multi_down.unload()
            self.multi_down = None
        self.routing_cfg = None
        self._router_lora_cfg = None
        self.experts_cfg = None
        self.e_score_correction_bias = None
        self.e_score_bias_vl = None
        self.tid2eid = None
        self.per_expert_scale = None
        self.bcast_sel_bsz1 = None
        self.bcast_weights_bsz1 = None
        self._lora_bank = None
        super().unload()


    def _lora_clear_cache(self):
        self._router_lora_cfg = None
        self._lora_bank = None

    def _build_router_lora_cfg(self):
        rg = self.routing_gate
        if rg is None or self.routing_cfg is None or not has_runtime_lora(rg):
            return None
        base = self.routing_cfg.gate_tensor
        h, e = base.shape
        eff = base.float().clone()
        perm = getattr(self, "_split_perm", None)
        perm_t = torch.tensor(perm, device = eff.device) if perm is not None else None
        for lora, a in rg.lora_a_tensors.items():
            b = rg.lora_b_tensors.get(lora)
            if b is None:
                continue
            # A is [r, in], B is [r, out]; delta [h, e] matches gate_tensor [hidden, num_experts]
            a_ = a[:, :h] if a.shape[1] >= h else F.pad(a, (0, h - a.shape[1]))
            b_ = b[:, :e] if b.shape[1] >= e else F.pad(b, (0, e - b.shape[1]))
            delta = a_.to(eff.device, torch.float32).T @ b_.to(eff.device, torch.float32)
            if perm_t is not None:
                delta = delta[:, perm_t]
            eff += delta
        return replace(
            self.routing_cfg,
            gate_tensor = eff.to(base.dtype).contiguous(),
            gate_tensor_t = None,
            gate_i8 = None,
            gate_sb = None,
            gate_tensor_f32 = None,
        )

    def _lora_refresh(self):
        # Runtime LoRA routing for this layer, recomputed only when an adapter was attached or
        # detached (lora_epoch)
        self._lora_epoch = lora_epoch.value
        self._experts_lora = has_runtime_lora(*self.gates, *self.ups, *self.downs)
        # Stacked adapter for the batched decode path (None: no adapter, or one the bank doesn't take)
        self._lora_bank = None
        if self._experts_lora and _moe_lora_bank and self.num_local_experts == self.num_experts:
            self._lora_bank = _ExpertLoRABank.build(self.gates if self.gated else [], self.ups, self.downs)
            if self._lora_bank is not None and self.device is not None and torch.device(self.device).type == "cuda":
                # The per-expert tensors the stacks replaced are free now but too small to be reused
                # for the next layer's stacks; hand them back so loading doesn't hold both
                torch.cuda.empty_cache()
        self._shared_gate_lora = has_runtime_lora(self.shared_gate)
        self._sh_fused_lora = bool(self.bc_sh_exp) and (
            not lora_graphed(*self.shared_experts.gates, *self.shared_experts.ups,
                             *self.shared_experts.downs) or
            self._shared_gate_lora
        )
        self._router_lora_cfg = self._build_router_lora_cfg()
        if (self._router_lora_cfg is not None or self._lora_bank is not None) and not self._lora_hook_registered:
            lora_epoch.add_hook(self._lora_clear_cache)
            self._lora_hook_registered = True

    def _lora_bank_forward(self, y, params, order, es, token_sorted, weight_sorted, counts, num_ex, final_hidden_states):
        """Routed experts with a runtime LoRA, every assignment of the layer at once. Same math as the
        per-expert torch path (base projection, + adapter, activation, down, + adapter, weight, sum);
        only the launch count differs: three base launches per picked expert and a fixed handful for
        the adapter, the activation and the accumulation."""
        bank = self._lora_bank
        n = es.shape[0]
        mask = None
        if n > LORA_BANK_GATHER_ASN and self.num_experts <= 128:
            mask = torch.zeros((n, self.num_experts, 1), dtype = torch.half, device = y.device)
            mask.view(n, self.num_experts).scatter_(1, es.unsqueeze(1), 1.0)
        xs = y.index_select(0, token_sorted)
        in_f = self.ups[0].in_features
        if xs.shape[1] < in_f:
            xs = F.pad(xs, (0, in_f - xs.shape[1]))
        if xs.dtype != torch.half:
            xs = xs.half()
        spans = []
        ul, gl = [], []
        s = 0
        for e in range(num_ex):
            c = counts[e]
            if not c:
                continue
            xc = xs[s:s + c]
            ul.append(self.ups[e].inner.forward(xc, params, None))
            if self.gated:
                gl.append(self.gates[e].inner.forward(xc, params, None))
            spans.append((e, s, c))
            s += c
        if not spans:
            return
        u = torch.cat(ul) if len(ul) > 1 else ul[0]
        bank.add("up", xs, es, mask, u)
        if self.gated:
            g = torch.cat(gl) if len(gl) > 1 else gl[0]
            bank.add("gate", xs, es, mask, g)
            a = u if self.interm_dtype == torch.half else torch.empty_like(u, dtype = torch.half)
            self.activation_fn_call(g, u, a, self.act_limit)
        else:
            a = self.gateless_act(u)
            if a.dtype != torch.half:
                a = a.half()
        d0 = self.downs[0]
        if a.shape[1] < d0.in_features:
            a = F.pad(a, (0, d0.in_features - a.shape[1]))
        elif not a.is_contiguous():
            a = a.contiguous()
        dl = [self.downs[e].inner.forward(a[s:s + c], params, None) for e, s, c in spans]
        d = torch.cat(dl) if len(dl) > 1 else dl[0]
        if d0.trim_padded_out and d0.out_features != d0.out_features_unpadded:
            d = d[:, :d0.out_features_unpadded].contiguous()
        bank.add("down", a, es, mask, d)
        d.mul_(weight_sorted.unsqueeze(1))
        # Fixed-order sum: back to (token, pick) order, then each token's picks summed in pick order
        # (an index_add_ over the repeated token rows would add in arrival order)
        inv_order = torch.empty_like(order).scatter_(0, order, torch.arange(n, device = order.device))
        k = n // final_hidden_states.shape[0]
        final_hidden_states += d.index_select(0, inv_order).view(-1, k, d.shape[1]).sum(1)

    def _bszn_cap(self) -> int:
        # Rows the scratch of the fused decode kernels is sized for: one slot per (row, pick), at most 256
        # slots a launch
        return min(MAX_BSZN, 256 // self.num_experts_per_tok)

    def _bszn_max(self) -> int:
        # Rows that take the fused decode kernels
        return min(DECODE_MAX_BSZ, self._bszn_cap())

    def _bc_route_arm(self) -> bool:
        """Whether a decode-sized step of this layer is nothing but its router and the fused decode kernels,
        in which case both run as one call (BC_BlockSparseMLP.run_bszN_routed). Decided at first use, when the
        router's weights have arrived; the CPU offload state, which can change later, is checked per call"""
        ok = (
            self.bc is not None and self.is_quantized and not self.config.infer_params.no_reconstruct and
            self.routing_gate is not None and self.router_type in ("dots", "std", "std_bias") and
            self.router_pre_norm is None and self.routed_pre_norm is None and self.routed_post_norm is None and
            self.latent_in is None and self.latent_out is None and
            not self.alt_residual_channel and self.routing_device is None and not self.tp_reduce and
            self.intermediate_size > 0 and self.num_local_experts == self.num_experts and
            (not self.shared_experts or self.bc_sh_exp)
        )
        if ok:
            cfg = self.routing_cfg
            _gate_t(cfg)
            if self.router_type == "dots":
                self.bc.set_router(
                    cfg.gate_tensor, _esb_h(cfg), cfg.routed_scaling_factor, cfg.gate_tensor_t,
                    ROUTING_ACT_SIGMOID, cfg.gate_i8, cfg.gate_sb, 0, None,
                )
            else:
                self.bc.set_router(
                    cfg.gate_tensor,
                    cfg.router_bias if self.router_type == "std_bias" else None,
                    1.0, cfg.gate_tensor_t, 0, cfg.gate_i8, cfg.gate_sb, 1, cfg.per_expert_scale,
                )
        return ok


    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:

        if self.alt_residual_channel:
            y = params["residual"].view(-1, self.hidden_size)
        else:
            y = x.view(-1, self.hidden_size)
        bsz = y.shape[0]
        bc_sh_exp = False
        if params.get("autosplit_measure"):
            self._measure_rows = bsz
        # Shape of the routed sum: the experts' width is the latent width in a latent MoE
        eshape = x.shape[:-1] + (self.expert_size,)

        # Refresh runtime-LoRA routing state once per epoch change
        if self._lora_epoch != lora_epoch.value:
            self._lora_refresh()
        use_lora = params.get("use_lora", True)
        experts_lora = use_lora and self._experts_lora
        sh_fused_lora = use_lora and self._sh_fused_lora
        router_lora_cfg = self._router_lora_cfg if use_lora else None

        # Decode-sized step of a plain quantized layer: router and fused decode kernels as one call
        if bsz <= self._bszn_max() and self.bc_routable is not False:
            if self.bc_routable is None:
                self.bc_routable = self._bc_route_arm()
            if (
                self.bc_routable and not self.cpu_offload and self.cpu_split_first is None and
                not experts_lora and not sh_fused_lora and router_lora_cfg is None and
                not (params.get("activate_all_experts") or params.get("autosplit_measure") or
                     params.get("tp_warmup") or "capture_sens" in params)
            ):
                cfg = self.routing_cfg
                if bsz == 1:
                    logits, sel, w = cfg.router_logits_bsz1, cfg.selected_experts_bsz1, cfg.routing_weights_bsz1
                else:
                    logits, sel, w = _routing_buffers(cfg, bsz, y.device)
                if use_lora:
                    self.bc.run_bszN_routed(y, logits, sel, w)
                else:
                    self.bc.run_bszN_routed(y, logits, sel, w, False)
                out = self.experts_cfg.out_bszn[:bsz].view(eshape)
                return out if out_dtype is None else out.to(out_dtype)

        # Eligibility for the fused decode kernels (bsz 1..MAX_BSZN): computed up front so it
        # can override the f_threshold-based routing below (bsz>=f_threshold would otherwise
        # always fall through to the exl3_moe/dense path first, capping this tier's reach at
        # f_threshold-1 instead of MAX_BSZN). Expert-range shards (CPU split, TP) are masked
        # inside the kernel (out-of-range picks contribute exact zeros). Shared experts run
        # through BC_GatedMLP's own multi-row graph ahead of the kernel (see mlp.py)
        bszn_eligible = self.bc is not None and bsz <= self._bszn_max()

        # Routing
        if self.router_pre_norm:
            z = self.router_pre_norm.forward(y, params, out_dtype = torch.half)
        else:
            z = y

        routing_cfg = router_lora_cfg or self.routing_cfg
        has_local_router = self.routing_gate is not None or (
            self.router_type == "ernie" and routing_cfg is not None
        )
        if has_local_router:
            selected_experts, routing_weights = self.routing_fn(bsz, routing_cfg, z, params)
            if params.get("activate_all_experts") and "capture_qmaps" in params:
                selected_experts, routing_weights = \
                    self.capture_pass_experts(selected_experts, routing_weights, params["capture_qmaps"])
        elif bsz == 1:
            # Stable broadcast targets rather than per-call allocations
            if self.bcast_sel_bsz1 is None:
                self.bcast_sel_bsz1 = torch.empty((1, self.num_experts_per_tok), dtype = torch.long, device = self.device)
                self.bcast_weights_bsz1 = torch.empty((1, self.num_experts_per_tok), dtype = torch.half, device = self.device)
            selected_experts = self.bcast_sel_bsz1
            routing_weights = self.bcast_weights_bsz1
        else:
            selected_experts = torch.empty((bsz, self.num_experts_per_tok), dtype = torch.long, device = self.device)
            routing_weights = torch.empty((bsz, self.num_experts_per_tok), dtype = torch.half, device = self.device)

        # Extra norm (Gemma4)
        if self.routed_pre_norm:
            y = self.routed_pre_norm.forward(y, params, out_dtype = torch.half)

        # Latent MoE: the experts (GPU and CPU-resident alike) see the projected input
        if self.latent_in is not None:
            y = self.latent_in.forward(y, params)

        # Calibration with every expert active: the routing the model would actually do, as dense per-expert
        # row weights (zero where an expert is not selected), weights the experts' output sensitivity,
        # latent_out's routed input sum (so latent_out is calibrated on the true top-K sum rather than the
        # diluted all-experts sum) and, with affinity-weighted expert Hessians (convert.py --moe_affinity_eps),
        # their Hessians
        aff = params.get("moe_affinity")
        pass_qmaps = params.get("capture_qmaps")
        latent_routed_cap = (
            has_local_router and
            bool(params.get("activate_all_experts")) and
            self.latent_out is not None and
            "capture" in params and
            bool(self.latent_out.qmap) and
            (pass_qmaps is None or self.latent_out.qmap in pass_qmaps)
        )
        sens_weights = None
        aff_w = None
        routed_w_cap = None
        if has_local_router and params.get("activate_all_experts"):
            need_sens = "capture_sens" in params and self.gated
            if need_sens or aff is not None or latent_routed_cap:
                sel, w = self.routing_fn(
                    bsz, routing_cfg, z, {k: v for k, v in params.items() if k != "activate_all_experts"})
                routed_w = torch.zeros((bsz, self.num_experts), dtype = torch.float, device = y.device)
                routed_w.scatter_(1, sel, w.float())
                if need_sens:
                    sens_weights = routed_w
                if latent_routed_cap:
                    routing_weights = routed_w.gather(1, selected_experts).to(routing_weights.dtype)
                    routed_w_cap = routed_w
                if aff is not None:
                    aff_w = routed_w.clamp_min(0)
                    # Keep the per-expert weight sums and all (expert input, routing) rows in host memory for
                    # the per-expert gate/up Hessians, built just before quantization (see
                    # conversion/moe_affinity.py). Once per module when the capture runs in passes
                    if pass_qmaps is None or self.ups[0].qmap in pass_qmaps:
                        st = aff["layers"].setdefault(self.key, {"x": [], "sel": [], "w": [], "psum": 0.0, "rows": 0})
                        st["psum"] = st["psum"] + routed_w.sum(0)
                        st["rows"] += bsz
                        st["x"].append(y.to(torch.bfloat16 if y.dtype == torch.bfloat16 else torch.float16).cpu())
                        st["sel"].append(sel.to(torch.int16 if self.num_experts <= 32767 else torch.int32).cpu())
                        st["w"].append(w.half().cpu())
        elif "capture_sens" in params and self.gated and has_local_router:
            sens_weights = torch.zeros((bsz, self.num_experts), dtype = torch.float, device = y.device)
            sens_weights.scatter_(1, selected_experts, routing_weights.float())

        if params.get("tp_warmup"):
            # Warmup runs without collectives on garbage-but-finite streams: every rank takes a
            # random (valid, spread-out) selection instead of routing, which exercises the
            # expert paths at realistic row counts (and ranks without a gate have no selection)
            selected_experts.random_(0, self.num_experts)
            routing_weights.fill_(1.0 / self.num_experts_per_tok)
        elif self.routing_device is not None:
            # Selection made on the routing rank and broadcast (router types not yet on the
            # deterministic paths, or EXL3_TP_ROUTING_CHECK, which keeps the broadcast so this
            # rank's own selection can be compared against it)
            check = _routing_check and self.routing_device != self.device and self.routing_gate is not None
            if check:
                local_sel, local_w = selected_experts.clone(), routing_weights.clone()
            params["backend"].broadcast(selected_experts, src_device = self.routing_device)
            params["backend"].broadcast(routing_weights, src_device = self.routing_device)
            if check:
                _routing_check_compare(self.key, local_sel, local_w, selected_experts, routing_weights)

        # Runtime-LoRA guards (experts_lora / sh_fused_lora computed above, gated by use_lora)

        # CPU expert offload (block_sparse_mlp_cpu.py): split layers hand the tail experts'
        # share to the worker now so it computes concurrently with the GPU expert paths below
        # (folded back in by cpu_split_combine); whole-layer offload replaces the routed sum.
        # Offloaded GPU expert modules are never resident on GPU, so reject routed-expert LoRA
        # loudly rather than silently bypassing it.
        cpu_partial = None
        cpu_pending = None
        if self.cpu_split_first is not None:
            if experts_lora:
                raise RuntimeError(
                    f"{self.key}: runtime LoRA on routed expert projections is not supported "
                    f"with CPU expert split (tail expert weights are not resident on GPU)"
                )
            if not params.get("autosplit_measure"):
                cpu_partial, cpu_pending = self.cpu_split_submit(y, bsz, selected_experts, routing_weights)

        fhs_ext = None
        if self.cpu_offload:
            if experts_lora:
                raise RuntimeError(
                    f"{self.key}: runtime LoRA on routed expert projections is not supported "
                    f"with CPU expert offload (expert weights are not resident on GPU)"
                )
            final_hidden_states, cpu_pending = self.cpu_offload_issue(
                eshape, y, selected_experts, routing_weights, params)

        # Empty slice
        elif self.intermediate_size == 0 or self.num_local_experts == 0:
            final_hidden_states = torch.zeros(eshape, dtype = torch.float, device = y.device)

        # Torch/C++/fused path
        elif (
            (bsz >= self.f_threshold and not bszn_eligible) or not self.is_quantized or
            self.config.infer_params.no_reconstruct or experts_lora or sh_fused_lora or
            not (self.support_quant_paths or bszn_eligible)
        ):
            # One spare row: the batched reconstruct tier's padding sink (never read back)
            fhs_ext = torch.zeros((y.shape[0] + 1, y.shape[1]), dtype = torch.float, device = y.device)
            final_hidden_states = fhs_ext[:y.shape[0]]

            # Calibration capture with every expert active, output not needed (convert.py
            # discards the capture pass's output and advances the state with the quantized
            # layer): only the experts' input statistics matter. Every expert sees every row in
            # order, so no gather; the down projection only needs its input captured, so no down
            # matmul on unrouted rows. For latent MoEs on the pass capturing latent_out, the down
            # projection runs only on each expert's routed rows (~top_k/E of tokens) and scatters
            # into final_hidden_states so latent_out still captures the exact routed sum.
            capture_fast = (
                params.get("capture_only") and params.get("activate_all_experts") and "capture" in params and
                (self.num_local_experts is None or self.num_local_experts == self.num_experts)
            )
            if capture_fast:
                self._capture_all_experts(
                    y, selected_experts, sens_weights, aff_w, params,
                    routed_out = final_hidden_states if latent_routed_cap else None,
                    routed_w = routed_w_cap,
                )

            # if self.routing_device is None or self.num_local_experts == self.num_experts:
            #     expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes = self.num_local_experts)
            # else:
            #     selected_experts -= self.routing_first
            #     invalid = (selected_experts < 0) | (selected_experts >= self.num_local_experts)
            #     shifted = torch.where(invalid, torch.zeros_like(selected_experts), selected_experts + 1)
            #     expert_mask = F.one_hot(shifted, num_classes = self.num_local_experts + 1)[..., 1:]

            if not capture_fast and (self.num_local_experts is None or self.num_local_experts > 0):

                num_ex = self.num_local_experts or self.num_experts

                num_tokens, top_k = selected_experts.shape
                E = self.num_local_experts

                # Flatten assignments
                flat_expert_global = selected_experts.reshape(-1)               # [num_tokens * top_k]
                flat_weight = routing_weights.reshape(-1)                       # [num_tokens * top_k]

                # Token indices corresponding to each flattened assignment
                flat_token = buffered_interleaved_arange(num_tokens, top_k, device = y.device)

                # Map to local expert ids whenever this module holds a slice (TP shard or
                # CPU expert split), not only in the multi-device routing case
                if self.num_local_experts == self.num_experts:
                    flat_expert_local = flat_expert_global
                else:
                    flat_expert_local = flat_expert_global - self.routing_first
                    valid = (flat_expert_local >= 0) & (flat_expert_local < E)
                    flat_expert_local = torch.where(valid, flat_expert_local, torch.full_like(flat_expert_local, E))

                # Group once by local expert id (including sentinel for expert-P mode)
                expert_sorted, order = flat_expert_local.sort()
                token_sorted = flat_token[order]
                weight_sorted = flat_weight[order]

                # Count how many assignments per expert from the already-sorted expert ids via
                # searchsorted (avoids a host sync from bincount and avoids serialized int64 atomics
                # on the out-of-shard sentinel bucket under TP / CPU expert-split). A token picks
                # each expert at most once, so with no more rows than the fused kernel's row capacity
                # no expert can exceed it: the counts stay on the device and everything is fused.
                # Larger batches read the counts back to plan the tiers (one sync per layer).
                A = flat_expert_local.shape[0]
                pre_gpu_cnt = getattr(self, "_split_prefill_gpu_counts", None)
                self._split_prefill_gpu_counts = None
                fused_ok = self.fused_mode_buffers is not None and not experts_lora
                if pre_gpu_cnt is not None and len(pre_gpu_cnt) == E + 1:
                    import numpy as np
                    expert_count_list = pre_gpu_cnt
                    cnt = np.asarray(pre_gpu_cnt, dtype = np.int64)
                    expert_count = host_to_device(torch.from_numpy(cnt), y.device)
                else:
                    bounds = torch.searchsorted(expert_sorted, _count_bins(y.device, E + 2, expert_sorted.dtype))
                    expert_count = bounds[1:] - bounds[:-1]
                    if fused_ok and num_tokens <= self.fused_rows:
                        expert_count_list = None
                        cnt = None
                    else:
                        cnt = expert_count.cpu().numpy()
                        expert_count_list = cnt.tolist()
                # Tier plan: fused kernel for experts up to self.fused_rows rows, batched reconstruct groups
                # above that up to the tile cap, per-expert reconstruct beyond
                recon = None
                groups = []
                min_rows = 0
                fmask = None
                if expert_count_list is None:
                    fused_total = num_tokens * top_k
                else:
                    import numpy as np
                    cf = cnt[:num_ex]
                    fused_total = 0
                    if fused_ok:
                        min_rows = self.fused_rows
                        fmask = (cf > 0) & (cf <= self.fused_rows)
                        fused_total = int(cf[fmask].sum())
                    if not experts_lora:
                        recon = self._batch_recon_layer(y)
                    if recon is not None:
                        lim = max(min_rows, TEMP_ROWS_GRAPH)
                        heavy = np.nonzero((cf > lim) & (cf <= recon.max_rows))[0].tolist()
                        if heavy:
                            groups = recon.plan(heavy, lambda e: expert_count_list[e])
                # Deterministic accumulation (FUSED_DET): every assignment of the fused and
                # batched tiers gets a slot in one fp32 scratch (fused experts: count rows each,
                # weighted by the kernel; batched experts: their group's padded row count each,
                # unweighted) and exl3_moe_gather sums each token's slots in k order, so identical
                # inputs give identical outputs. On large prefill chunks where total slots exceed
                # RECON_ROWS, groups run in waves reusing one bounded scratch buffer and gathering
                # per wave (zero extra expert dequantizations, deterministic wave order).
                scratch = tables = inv_order = None
                wave_mode = False
                group_waves = None
                wave_tbls = None
                fused_tbl = None
                starts_d = None
                if FUSED_DET and (fused_total or groups):
                    inv_order = torch.empty_like(order).scatter_(
                        0, order, torch.arange(A, device = order.device))
                    if expert_count_list is None:
                        # Row num_ex of expert_count is the sentinel bucket for picks outside this
                        # module's expert slice (TP shard, CPU split). Its slots are never written,
                        # so the gather below is restricted to the first num_ex table rows
                        expert_start = torch.cumsum(expert_count, 0) - expert_count
                        tables = torch.stack([expert_start, expert_start, (expert_count > 0).long()])
                        n_slots = fused_total
                        scratch = torch.empty((max(n_slots, 1), y.shape[1]), dtype = torch.float, device = y.device)
                    else:
                        E1 = len(expert_count_list)
                        starts_np = np.concatenate(([0], np.cumsum(cnt[:-1]))).astype(np.int64)
                        grp_layouts = [recon.layout([expert_count_list[e] for e in grp]) for grp in groups]
                        total_slots = fused_total + sum(rg for _, rg in grp_layouts)
                        if groups and ((_moe_sub_chunk > 0 and total_slots > RECON_ROWS) or RECON_FP16_OUT):
                            wave_mode = True
                            # Pack groups into waves capped at wave_cap (double rows when fp16 scratch)
                            wave_cap = (RECON_ROWS * 2) if RECON_FP16_OUT else RECON_ROWS
                            group_waves = []
                            cur_g = []
                            cur_s = 0
                            for grp, (offs, rows_g) in zip(groups, grp_layouts):
                                if cur_g and cur_s + rows_g > wave_cap:
                                    group_waves.append((cur_g, cur_s))
                                    cur_g = []
                                    cur_s = 0
                                cur_g.append((grp, offs, rows_g))
                                cur_s += rows_g
                            if cur_g:
                                group_waves.append((cur_g, cur_s))
                            max_wave_slots = max(ws for _, ws in group_waves)
                            # Pack starts + optional fused (base, kind) + all wave (base, kind) in one H2D
                            n_rows_tbl = 1 + (2 if fused_total else 0) + 2 * len(group_waves)
                            tbl_np = np.zeros((n_rows_tbl, E1), dtype = np.int64)
                            tbl_np[0] = starts_np
                            row_i = 1
                            if fused_total:
                                fc = np.where(fmask, cf, 0)
                                tbl_np[row_i, :num_ex] = np.cumsum(fc) - fc
                                tbl_np[row_i + 1, :num_ex] = fmask.astype(np.int64)
                                row_i += 2
                            wave_row0 = row_i
                            for w_groups, _ in group_waves:
                                slot_w = 0
                                for grp, offs, rows_g in w_groups:
                                    for b, e in enumerate(grp):
                                        tbl_np[row_i, e] = slot_w + offs[b]
                                        tbl_np[row_i + 1, e] = 2
                                    slot_w += rows_g
                                row_i += 2
                            all_tbls = host_to_device(torch.from_numpy(tbl_np), y.device)
                            starts_d = all_tbls[0]
                            if fused_total:
                                fused_tbl = all_tbls[1:3]
                            wave_tbls = all_tbls[wave_row0:]
                            if RECON_FP16_OUT:
                                scratch = torch.empty((max(fused_total, 1), y.shape[1]), dtype = torch.float, device = y.device) if fused_total else None
                                wave_scratch_slots = max_wave_slots
                            else:
                                scratch = torch.empty((max(max(fused_total, max_wave_slots), 1), y.shape[1]), dtype = torch.float, device = y.device)
                                wave_scratch_slots = 0
                        else:
                            base = np.zeros(E1, dtype = np.int64)
                            kind = np.zeros(E1, dtype = np.int64)
                            n_slots = 0
                            if fused_ok:
                                # Fused experts take count rows each, in expert order
                                fc = np.where(fmask, cf, 0)
                                base[:num_ex] = np.cumsum(fc) - fc
                                kind[:num_ex] = fmask.astype(np.int64)
                                n_slots = fused_total
                            for grp, (offs, rows_g) in zip(groups, grp_layouts):
                                for b, e in enumerate(grp):
                                    base[e] = n_slots + offs[b]; kind[e] = 2
                                n_slots += rows_g
                            tables = host_to_device(torch.from_numpy(np.stack([base, starts_np, kind])), y.device)
                            scratch = torch.empty((max(n_slots, 1), y.shape[1]), dtype = torch.float, device = y.device)

                fused_scratch = (scratch[:fused_total] if wave_mode else scratch) if scratch is not None else None
                fused_base = fused_tbl[0] if wave_mode and fused_tbl is not None else (tables[0] if tables is not None else None)
                def run_fused(num_active, count_lo = 1, count_hi = self.fused_rows, m_tile = 16, order = None):
                    # Gateless: the up module stands in for the gate pointer tables (the kernel
                    # skips the gate GEMM when activation_fn_idx is MOE_ACT_RELU2_NOGATE)
                    multi_gate = self.multi_gate if self.gated else self.multi_up
                    ext.exl3_moe(
                        y,
                        final_hidden_states,
                        expert_count,
                        token_sorted,
                        weight_sorted,
                        self.fused_mode_buffers.temp_state_g,
                        self.fused_mode_buffers.temp_state_u,
                        self.fused_mode_buffers.temp_intermediate_g,
                        self.fused_mode_buffers.temp_intermediate_u,
                        self.activation_fn_idx,
                        multi_gate.K,
                        self.multi_up.K,
                        self.multi_down.K,
                        multi_gate.ptrs_trellis,
                        multi_gate.ptrs_suh,
                        multi_gate.ptrs_svh,
                        self.multi_up.ptrs_trellis,
                        self.multi_up.ptrs_suh,
                        self.multi_up.ptrs_svh,
                        self.multi_down.ptrs_trellis,
                        self.multi_down.ptrs_suh,
                        self.multi_down.ptrs_svh,
                        multi_gate.mcg,
                        multi_gate.mul1,
                        self.multi_up.mcg,
                        self.multi_up.mul1,
                        self.multi_down.mcg,
                        self.multi_down.mul1,
                        self.act_limit,
                        self.act_limit2,
                        num_active,
                        fused_scratch, fused_base,
                        count_lo, count_hi, m_tile, order
                    )
                # num_active -1 = unknown (all fused), kernel launches at max concurrency
                if fused_ok and (expert_count_list is None or fused_total > 0):
                    if expert_count_list is None:
                        run_fused(-1)
                    else:
                        cfm = cf[fmask]
                        t1 = int(((cfm > MTILE_T1) & (cfm <= MTILE_T2)).sum())
                        t2 = int((cfm > MTILE_T2).sum())
                        if self.mtile_ok and (t1 or t2):
                            # One launch per row tile over its expert range, largest first
                            t0 = int(cfm.shape[0]) - t1 - t2
                            if t2:
                                run_fused(t2, MTILE_T2 + 1, self.fused_rows, 64,
                                          self._fused_order(cf, MTILE_T2 + 1, self.fused_rows, y.device))
                            if t1:
                                run_fused(t1, MTILE_T1 + 1, MTILE_T2, 32)
                            if t0:
                                run_fused(t0, 1, MTILE_T1, 16)
                        else:
                            run_fused(int(cfm.shape[0]))
                    if wave_mode and fused_total:
                        ext.exl3_moe_gather(final_hidden_states, scratch[:fused_total], flat_expert_local, inv_order,
                                            starts_d[:num_ex], fused_tbl[0, :num_ex], fused_tbl[1, :num_ex], weight_sorted)
                # Batched reconstruct tier (into slots when deterministic, else accumulating)
                batched = ()
                if wave_mode:
                    if RECON_FP16_OUT:
                        del scratch
                        wave_scratch = torch.empty((max(wave_scratch_slots, 1), y.shape[1]), dtype = torch.half, device = y.device)
                    else:
                        wave_scratch = scratch
                    y_c = y if y.is_contiguous() else y.contiguous()
                    starts_list = [0]
                    for c in expert_count_list:
                        starts_list.append(starts_list[-1] + c)
                    layer_meta = recon.pack_groups_meta(groups, starts_list, expert_count_list)
                    batched = set()
                    off = 0
                    for wi, (w_groups, w_slots) in enumerate(group_waves):
                        slot = 0
                        for grp, _, rows_g in w_groups:
                            B = len(grp)
                            recon.run_group(
                                y_c, fhs_ext, token_sorted, weight_sorted,
                                grp, [starts_list[e] for e in grp], [expert_count_list[e] for e in grp],
                                out_slab = wave_scratch[slot : slot + rows_g],
                                meta_d = layer_meta[:, off : off + B])
                            slot += rows_g
                            off += B
                            batched.update(grp)
                        ext.exl3_moe_gather(
                            final_hidden_states, wave_scratch[:w_slots], flat_expert_local, inv_order,
                            starts_d[:num_ex], wave_tbls[2 * wi, :num_ex], wave_tbls[2 * wi + 1, :num_ex],
                            weight_sorted)
                    del wave_scratch, inv_order, starts_d, fused_tbl, wave_tbls, all_tbls, layer_meta
                    if not RECON_FP16_OUT:
                        del scratch
                else:
                    if groups:
                        batched = self._run_batch_recon(
                            recon, y, fhs_ext, token_sorted, weight_sorted, expert_count_list, groups,
                            scratch, tables)
                    # One fixed-order gather over every slot
                    if scratch is not None:
                        ext.exl3_moe_gather(final_hidden_states, scratch, flat_expert_local, inv_order,
                                            tables[1, :num_ex], tables[0, :num_ex], tables[2, :num_ex], weight_sorted)
                        del scratch, tables, inv_order

                out_state = None
                interm = None
                interm_a = None
                max_count = 0
                start = 0

                # Runtime LoRA on the experts, decode-sized call: base projections per expert on
                # slices of the expert-sorted rows, adapter deltas batched over the whole layer
                bank_done = False
                if (
                    experts_lora and self._lora_bank is not None and A <= LORA_BANK_MAX_ASN and
                    sens_weights is None and aff_w is None and "capture" not in params and "ovr" not in params
                ):
                    self._lora_bank_forward(
                        y, params, order, expert_sorted, token_sorted, weight_sorted,
                        expert_count_list, num_ex, final_hidden_states)
                    bank_done = True

                # expert_count_list None: everything already handled by the fused kernel above
                dq_sub = _moe_sub_chunk if (_moe_sub_chunk > 0 and "capture" not in params and "capture_sens" not in params) else 0
                for expert_idx in range(num_ex if expert_count_list is not None and not bank_done else 0):
                    count = expert_count_list[expert_idx]
                    end = start + count
                    if count <= min_rows or expert_idx in batched:
                        start = end
                        continue

                    top_x = token_sorted[start:end]
                    w = weight_sorted[start:end].unsqueeze(1)

                    if self.bc is not None and self.support_quant_paths and not experts_lora:
                        # Graph path
                        if count <= TEMP_ROWS_GRAPH:
                            current_state = y.index_select(0, top_x)
                            self.bc.run_single_expert(current_state, expert_idx)
                            current_state = self.experts_cfg.out_d2[:count]
                            current_state.mul_(w)
                            _index_accum(final_hidden_states, top_x, current_state)

                        # DQ path: slab very heavy experts (> dq_sub rows) so single-expert
                        # workspaces stay bounded instead of scaling to full chunk size
                        else:
                            step = dq_sub if (dq_sub > 0 and count > dq_sub) else count
                            for r0 in range(0, count, step):
                                r1 = min(r0 + step, count)
                                rc = r1 - r0
                                tx_s = top_x[r0:r1]
                                w_s = w[r0:r1]
                                current_state = y.index_select(0, tx_s)
                                if rc > max_count:
                                    out_state = torch.empty((rc, self.expert_size), dtype = torch.float, device = self.device)
                                    interm = torch.empty((rc * 2, self.intermediate_size_padded), dtype = self.interm_dtype, device = self.device)
                                    interm_a = interm[:rc] if self.interm_dtype == torch.half else \
                                        torch.empty_like(interm[:rc], dtype = torch.half)
                                    out_state_ = out_state
                                    interm_ = interm
                                    interm_a_ = interm_a
                                    max_count = rc
                                elif rc == max_count:
                                    out_state_ = out_state
                                    interm_ = interm
                                    interm_a_ = interm_a
                                else:
                                    out_state_ = out_state[:rc]
                                    interm_ = interm[:rc * 2]
                                    interm_a_ = interm_a[:rc]

                                yh = torch.empty((rc * 2, self.expert_size), dtype = torch.half, device = self.device)
                                self.bc.run_single_expert_dq(current_state, expert_idx, yh, interm_, interm_a_, out_state_)
                                del yh, current_state
                                out_state_.mul_(w_s)
                                _index_accum(final_hidden_states, tx_s, out_state_)
                    else:
                        # Torch path (slabbed by dq_sub for large chunks; dq_sub == 0 during calibration)
                        def mlp(exp_i, xc, tx_cur, do_sens = True):
                            u = self.ups[exp_i].forward(xc, params)
                            if self.gated:
                                g = self.gates[exp_i].forward(xc, params)
                                if do_sens and sens_weights is not None:
                                    exp_g = exp_i if self.num_local_experts == self.num_experts \
                                        else exp_i + self.routing_first
                                    sw = sens_weights[tx_cur, exp_g]
                                    routed = sw.nonzero().flatten()
                                    if routed.numel():
                                        capture_out_sensitivity(
                                            params["capture_sens"], self.gates[exp_i], self.ups[exp_i],
                                            self.downs[exp_i], g[routed], u[routed], self.activation_fn,
                                            self.act_limit, sw[routed], self.act_limit2
                                        )
                                a = u if self.interm_dtype == torch.half else torch.empty_like(u, dtype = torch.half)
                                self.activation_fn_call(g, u, a, self.act_limit)
                            else:
                                a = self.gateless_act(u)
                                if a.dtype != torch.half:
                                    a = a.half()
                            if aff_w is not None:
                                # Down Hessian also accumulated weighted by this expert's routing weight per row
                                exp_g = exp_i if self.num_local_experts == self.num_experts \
                                    else exp_i + self.routing_first
                                params["capture_row_w"] = aff_w[tx_cur, exp_g]
                                try:
                                    return self.downs[exp_i].forward(a, params)
                                finally:
                                    params.pop("capture_row_w", None)
                            return self.downs[exp_i].forward(a, params)

                        step = dq_sub if (dq_sub > 0 and count > dq_sub) else count
                        for r0 in range(0, count, step):
                            r1 = min(r0 + step, count)
                            tx_s = top_x[r0:r1]
                            w_s = w[r0:r1]
                            if latent_routed_cap:
                                # Accumulate only top-K routed rows into final_hidden_states (avoids both
                                # diluted all-experts weights and inf*0 NaNs from unselected experts)
                                routed = w_s.squeeze(1).nonzero().flatten()
                                d_q = self.downs[expert_idx].qmap
                                if pass_qmaps is not None:
                                    cap = params["capture"]
                                    u_q = self.ups[expert_idx].qmap
                                    g_q = self.gates[expert_idx].qmap if self.gated else None
                                    need_all = (
                                        (bool(d_q) and d_q in pass_qmaps) or
                                        (bool(u_q) and u_q in pass_qmaps and (u_q not in cap or cap[u_q]["first_key"] == self.ups[expert_idx].key)) or
                                        (bool(g_q) and g_q in pass_qmaps and (g_q not in cap or cap[g_q]["first_key"] == self.gates[expert_idx].key))
                                    )
                                    do_sens = (not d_q) or (d_q in pass_qmaps)
                                else:
                                    need_all = True
                                    do_sens = True
                                if need_all:
                                    current_state = y.index_select(0, tx_s)
                                    current_state = mlp(expert_idx, current_state, tx_s, do_sens = do_sens)
                                    if routed.numel():
                                        routed_out = current_state.index_select(0, routed)
                                        routed_out.mul_(w_s.index_select(0, routed))
                                        _index_accum(final_hidden_states, tx_s.index_select(0, routed), routed_out)
                                    del current_state
                                elif routed.numel():
                                    tx_r = tx_s.index_select(0, routed)
                                    current_state = y.index_select(0, tx_r)
                                    current_state = mlp(expert_idx, current_state, tx_r, do_sens = False)
                                    current_state.mul_(w_s.index_select(0, routed))
                                    _index_accum(final_hidden_states, tx_r, current_state)
                                    del current_state
                            else:
                                current_state = y.index_select(0, tx_s)
                                current_state = mlp(expert_idx, current_state, tx_s)
                                current_state.mul_(w_s)
                                _index_accum(final_hidden_states, tx_s, current_state)
                                del current_state
                    start = end

                # Release GPU-expert temporaries before cpu_split_combine / shared_experts run
                del out_state, interm, interm_a, token_sorted, weight_sorted, flat_expert_local, order

            final_hidden_states = final_hidden_states.reshape(eshape)

        # Fused decode kernels (bsz 1..MAX_BSZN): two launches run every (token, expert) slot
        # through the expert MLP (no sort/dedup -- overlap between tokens this small is rare and
        # not worth the argsort/bincount host-sync cost that the fused/exl3_moe path pays). Shared
        # experts (if present) run through their own multi-row BC_GatedMLP graph and are merged
        # inside the kernel. Expert-range shards (CPU split, TP) produce a partial sum here:
        # out-of-range picks are masked inside the kernel and contribute exact zeros. Every
        # quantized configuration that reaches this point has self.bc (it is built whenever the
        # quantized paths apply), so this is the last tier
        else:
            assert bszn_eligible and not experts_lora and not sh_fused_lora
            # On ROCm with a pending CPU-split handoff, keep the shared expert on main_stream
            # (unless EXL3_MOE_SHARED_STREAM=1 forces aux stream): cross-stream hipEvent syncs
            # contend with hipStreamWaitValue64 and slow CPU-split decode (issue #706), while
            # pure-GPU decode keeps the aux-stream overlap.
            if torch.version.hip and cpu_pending is not None:
                if use_lora:
                    self.bc.run_bszN(y, selected_experts, routing_weights, False)
                else:
                    self.bc.run_bszN(y, selected_experts, routing_weights, False, False)
            elif use_lora:
                self.bc.run_bszN(y, selected_experts, routing_weights)
            else:
                self.bc.run_bszN(y, selected_experts, routing_weights, True, False)
            final_hidden_states = self.experts_cfg.out_bszn[:bsz].view(eshape)
            bc_sh_exp = self.bc_sh_exp

        # Independent shared-expert work can cover the CPU job (split tail or whole layer)
        # before collect enqueues its stream wait. Fused shared experts have already run
        # inside the routed path. Keep prefill scheduling and the order of post norms / TP
        # collectives unchanged.
        shared_hidden_states = None
        if cpu_pending is not None and bsz <= self._bszn_max() and self.shared_experts and not bc_sh_exp:
            shared_hidden_states = self.shared_experts.forward(x, params)

        # CPU tail partial folds in before the post norms (nonlinear: they must see the
        # complete routed sum). Only pass fhs_ext when present so 4-arg stubs keep working.
        if fhs_ext is not None:
            final_hidden_states = self.cpu_split_combine(
                final_hidden_states, cpu_partial, cpu_pending, eshape, fhs_ext = fhs_ext
            )
        else:
            final_hidden_states = self.cpu_split_combine(
                final_hidden_states, cpu_partial, cpu_pending, eshape
            )

        # Latent MoE: optional RMSNorm on the routed latent sum before projecting back to residual width
        latent_reduced = False
        routed_latent_norm = getattr(self, "routed_latent_norm", None)
        routed_tp_owner = getattr(self, "routed_tp_owner", None)
        has_shared_experts = getattr(self, "has_shared_experts", self.shared_experts is not None)
        shared_tp_replicated = getattr(self, "shared_tp_replicated", False)
        shared_tp_owner = getattr(self, "shared_tp_owner", None)
        if routed_latent_norm is not None:
            if self.tp_reduce:
                if routed_tp_owner is not None:
                    params["backend"].broadcast(final_hidden_states, routed_tp_owner)
                else:
                    self.tp_collect(
                        params["backend"],
                        final_hidden_states,
                        self.intermediate_size > 0 and self.num_local_experts > 0,
                    )
                latent_reduced = True
            final_hidden_states = routed_latent_norm.forward(final_hidden_states, params, out_dtype = torch.half)

        # Latent MoE: project the routed sum back to the residual width (linear, so under TP
        # each rank's partial sum projects on its own ahead of the reduction)
        if self.latent_out is not None:
            final_hidden_states = self.latent_out.forward(final_hidden_states.to(torch.half), params)

        # The post norms are nonlinear, so under TP their inputs must be complete sums, not
        # per-rank partials: reduce the routed and shared contributions separately before the
        # norms (Gemma4 MoE), after which every rank holds identical complete tensors and the
        # final reduction is skipped
        pre_norm_reduce = self.tp_reduce and (
            latent_reduced or
            self.routed_post_norm is not None or
            (has_shared_experts and self.shared_experts_post_norm is not None and not bc_sh_exp)
        )
        if pre_norm_reduce and not latent_reduced:
            if routed_tp_owner is not None:
                params["backend"].broadcast(final_hidden_states, routed_tp_owner)
            else:
                self.tp_collect(
                    params["backend"],
                    final_hidden_states,
                    self.intermediate_size > 0 and self.num_local_experts > 0
                )

        # Extra norm (Gemma4)
        if self.routed_post_norm:
            final_hidden_states = self.routed_post_norm.forward(final_hidden_states, params)

        # Shared experts (under pre_norm_reduce, ranks without a local shared_experts shard
        # still join the collective so every rank adds the same complete shared contribution)
        if (self.shared_experts or (pre_norm_reduce and has_shared_experts)) and not bc_sh_exp:
            if (
                self.shared_experts and
                shared_hidden_states is None and
                _moe_sub_chunk > 0 and bsz > _moe_sub_chunk and
                not pre_norm_reduce and self.shared_experts_post_norm is None and
                final_hidden_states.is_contiguous() and
                "capture" not in params and "capture_sens" not in params
            ):
                # Accumulate shared expert directly into final_hidden_states per sub-chunk to avoid
                # materializing a full-chunk fp32 shared output tensor alongside final_hidden_states
                x2 = x.reshape(1, bsz, self.hidden_size)
                if not x2.is_contiguous():
                    x2 = x2.contiguous()
                fhs2 = final_hidden_states.view(1, bsz, self.hidden_size)
                for r0 in range(0, bsz, _moe_sub_chunk):
                    r1 = min(r0 + _moe_sub_chunk, bsz)
                    xs = x2[:, r0:r1]
                    ys = self.shared_experts.forward(xs, params)
                    if self.shared_gate:
                        if r1 - r0 > 32 or (use_lora and self._shared_gate_lora):
                            zs = self.shared_gate.forward(xs, params)
                            ext.add_sigmoid_gate(ys, zs, fhs2[:, r0:r1])
                        else:
                            ext.add_sigmoid_gate_proj(ys, xs, fhs2[:, r0:r1], self.shared_gate.inner.weight)
                    else:
                        fhs2[:, r0:r1] += ys
                    del ys
            else:
                if self.shared_experts:
                    y = shared_hidden_states
                    if y is None:
                        y = self.shared_experts.forward(x, params)
                    if pre_norm_reduce and y.dtype != final_hidden_states.dtype:
                        y = y.to(final_hidden_states.dtype)
                else:
                    y = torch.zeros(
                        final_hidden_states.shape,
                        dtype = final_hidden_states.dtype,
                        device = self.device,
                    )
                if pre_norm_reduce and not shared_tp_replicated:
                    if shared_tp_owner is not None:
                        params["backend"].broadcast(y, shared_tp_owner)
                    else:
                        self.tp_collect(params["backend"], y, self.shared_experts is not None)
                if self.shared_experts_post_norm:
                    y = self.shared_experts_post_norm.forward(y, params)
                if self.shared_gate:
                    if bsz > 32 or (use_lora and self._shared_gate_lora):
                        z = self.shared_gate.forward(x, params)
                        ext.add_sigmoid_gate(y, z, final_hidden_states)
                    else:
                        ext.add_sigmoid_gate_proj(y, x, final_hidden_states, self.shared_gate.inner.weight)
                else:
                    final_hidden_states += y

        # Output reduction
        if self.tp_reduce and not pre_norm_reduce:
            self.tp_collect(
                params["backend"],
                final_hidden_states,
                (self.intermediate_size > 0 and self.num_local_experts > 0) or bool(self.shared_experts)
            )

        if out_dtype is not None:
            final_hidden_states = final_hidden_states.to(out_dtype)
        return final_hidden_states


    def _capture_all_experts(
        self, y, selected_experts, sens_weights, aff_w, params,
        routed_out = None, routed_w = None,
    ):
        """
        Calibration capture with every expert active when the full routed output is not needed: for
        each expert of the current capture pass (every row holds the same experts, see
        capture_pass_experts) the gate/up inputs (all rows, as they are) and the down input (the
        activation) are captured exactly as the general path does, with the same per-row routing
        weights for the down Hessian and the same output-sensitivity capture. When routed_out is
        given (latent MoE capturing latent_out), the down projection runs only on the routed rows
        (~top_k / num_experts of tokens) and accumulates into routed_out.
        """
        x = y if y.dtype == torch.half else y.half()
        experts = selected_experts[0].tolist()
        cap = params["capture"]
        pass_qmaps = params.get("capture_qmaps")

        # Deduplicate input capture_H across experts sharing the same qmap (typically all ups/gates
        # share one input qmap and receive the exact same x): call capture_H once per (qmap, width)
        # instead of E/2*E redundant count_inf_nan launches
        groups = {}
        for e in experts:
            projs = (self.ups[e], self.gates[e]) if self.gated else (self.ups[e],)
            for l in projs:
                if l.out_features and l.qmap and (pass_qmaps is None or l.qmap in pass_qmaps):
                    groups.setdefault((l.qmap, l.in_features), []).append(l)
        for (qmap, in_f), ls in groups.items():
            x_in = x if x.shape[-1] >= in_f else F.pad(x, (0, in_f - x.shape[-1]))
            if qmap not in cap:
                cap[qmap] = ls[0].init_H_data(True)
            d = cap[qmap]
            first_key = d["first_key"]
            first = next((l for l in ls if l.key == first_key), ls[0])
            before = d["inf_nan"].clone()
            first.capture_H(x_in, params)
            rest = len(ls) - 1
            if rest:
                delta = d["inf_nan"] - before
                d["num_total"] += x_in.numel() * rest
                d["inf_nan"] += delta * rest
        no_cap_params = {k: v for k, v in params.items() if k != "capture"}

        # Pre-extract routed (expert, token) pairs once across all experts (1 sync instead of E)
        # so output sensitivity, affinity-weighted down Hessians, and latent_out routed sums run
        # over only the routed rows
        sens = params.get("capture_sens") if (sens_weights is not None and self.gated) else None
        need_routed_out = routed_out is not None and routed_w is not None
        r_counts = None
        r_counts_t = None
        tok_all = exp_all = w_all = w_aff_all = w_routed_all = g_routed = u_routed = None
        if (sens is not None or aff_w is not None or need_routed_out) and len(experts):
            ref_m = sens_weights if sens is not None else (aff_w if aff_w is not None else routed_w)
            n_exp_full = ref_m.shape[1]
            full_range = (len(experts) == n_exp_full and experts == list(range(len(experts))))
            sw_sel = (sens_weights if full_range else sens_weights[:, experts]) if sens is not None else None
            aw_sel = (aff_w if full_range else aff_w[:, experts]) if aff_w is not None else None
            rw_sel = (routed_w if full_range else routed_w[:, experts]) if need_routed_out else None
            rmask = None
            for cond in (
                (sw_sel != 0) if sw_sel is not None else None,
                (aw_sel > 0) if aw_sel is not None else None,
                (rw_sel != 0) if rw_sel is not None else None,
            ):
                if cond is not None:
                    rmask = cond if rmask is None else (rmask | cond)
            nz = rmask.t().nonzero()
            if nz.numel():
                exp_all = nz[:, 0]
                tok_all = nz[:, 1]
                if sw_sel is not None:
                    w_all = sw_sel[tok_all, exp_all]
                if aw_sel is not None:
                    w_aff_all = aw_sel[tok_all, exp_all]
                if rw_sel is not None:
                    w_routed_all = rw_sel[tok_all, exp_all].float().contiguous()
                r_counts_t = torch.bincount(exp_all, minlength = len(experts))
                r_counts = r_counts_t.tolist()
            else:
                r_counts = [0] * len(experts)

        # Defer per-expert non-finite row count sync to one .tolist() after the loop
        down_bad = torch.zeros((len(experts),), dtype = torch.long, device = x.device)
        down_slots = []
        T = x.shape[0]
        cpp_info = self._capture_cpp_info(x, experts, aff_w, routed_out if need_routed_out else None) \
            if self._can_capture_cpp(x, experts, aff_w, routed_out if need_routed_out else None) else None
        if cpp_info is not None:
            packed_ug, packed_down, up_meta, up_gs, down_meta, down_gs = cpp_info
            if self.gated:
                act_id = {"silu": 0, "gelu": 1, "relu2": 2, "swiglu_oai": 3, "swiglu_softcap": 4}[self.activation_fn]
            else:
                act_id = {"relu2": 5, "clamped_relu2": 6}[self.activation_fn]
            interm_n = self.ups[experts[0]].out_features
            interm_fp32 = self.interm_dtype == torch.float
            xc = x if x.is_contiguous() else x.contiguous()
            if packed_ug:
                ups_bc = []
                gates_bc = []
                up_packed = [self.ups[e].inner.segments[0].packed.view(torch.uint8) for e in experts]
                up_scales = [self.ups[e].inner.segments[0].scale for e in experts]
                up_biases = [self.ups[e].inner.bias for e in experts]
                if self.gated:
                    gate_packed = [self.gates[e].inner.segments[0].packed.view(torch.uint8) for e in experts]
                    gate_scales = [self.gates[e].inner.segments[0].scale for e in experts]
                    gate_biases = [self.gates[e].inner.bias for e in experts]
                else:
                    gate_packed, gate_scales, gate_biases = [], [], []
            else:
                ups_bc = [self.ups[e].inner.bc for e in experts]
                gates_bc = [self.gates[e].inner.bc for e in experts] if self.gated else []
                up_packed, up_scales, up_biases = [], [], []
                gate_packed, gate_scales, gate_biases = [], [], []

            if need_routed_out:
                if packed_down:
                    downs_bc = []
                    down_packed = [self.downs[e].inner.segments[0].packed.view(torch.uint8) for e in experts]
                    down_scales = [self.downs[e].inner.segments[0].scale for e in experts]
                    down_biases = [self.downs[e].inner.bias for e in experts]
                else:
                    downs_bc = [self.downs[e].inner.bc for e in experts]
                    down_packed, down_scales, down_biases = [], [], []
            else:
                downs_bc = []
                down_packed, down_scales, down_biases = [], [], []

            down_H = []
            down_inf = []
            for j, e in enumerate(experts):
                down = self.downs[e]
                if down.qmap and (pass_qmaps is None or down.qmap in pass_qmaps):
                    if down.qmap not in cap:
                        cap[down.qmap] = down.init_H_data(True)
                    hd = cap[down.qmap]
                    hd["num_total"] += T * down.in_features
                    down_inf.append(hd["inf_nan"])
                    if hd["first_key"] == down.key:
                        down_H.append(hd["H"])
                        down_slots.append((j, down.qmap))
                    else:
                        down_H.append(None)
                else:
                    down_inf.append(None)
                    down_H.append(None)
            cap_js = [j for j, h in enumerate(down_H) if h is not None]
            if tok_all is not None and (sens is not None or (aff_w is not None and cap_js)):
                total_r = tok_all.shape[0]
                dt = torch.float if interm_fp32 else torch.half
                u_routed = torch.empty((total_r, interm_n), dtype = dt, device = xc.device)
                if self.gated:
                    g_routed = torch.empty((total_r, interm_n), dtype = dt, device = xc.device)
            ext.moe_capture_experts(
                xc, ups_bc, gates_bc, act_id, float(self.act_limit), float(self.act_limit2), interm_fp32,
                down_H, down_inf, down_bad, tok_all, r_counts or [], g_routed, u_routed,
                downs = downs_bc,
                routed_out = routed_out if (need_routed_out and tok_all is not None) else None,
                routed_w_all = w_routed_all,
                up_packed = up_packed, up_scales = up_scales, up_biases = up_biases,
                gate_packed = gate_packed, gate_scales = gate_scales, gate_biases = gate_biases,
                down_packed = down_packed, down_scales = down_scales, down_biases = down_biases,
                up_meta = up_meta, up_gs = up_gs,
                down_meta = down_meta, down_gs = down_gs,
                interm_dim = interm_n,
            )
            if aff_w is not None and cap_js:
                from .quant.exl3_lib.hessian_packed import accumulate_grouped_
                first_hd = cap[self.downs[experts[cap_js[0]]].qmap]
                grp = first_hd.get("_h_aff_group")
                if grp is None:
                    # Only allocate affinity Hessians for experts captured in this pass (multi-pass
                    # latent capture passes all experts for routed_out while capturing a subset)
                    n_cap = len(cap_js)
                    h_aff_buf = torch.zeros((n_cap, first_hd["H"].numel()), dtype = torch.float, device = xc.device)
                    aff_sum_buf = torch.zeros((n_cap,), dtype = torch.float, device = xc.device)
                    cap_idx_t = None if n_cap == len(experts) else torch.tensor(cap_js, dtype = torch.long, device = xc.device)
                    first_hd["_h_aff_group"] = (h_aff_buf, aff_sum_buf, cap_idx_t)
                    for ci, j in enumerate(cap_js):
                        hd = cap[self.downs[experts[j]].qmap]
                        hd["H_aff"] = h_aff_buf[ci]
                        hd["aff_sum"] = aff_sum_buf[ci]
                else:
                    h_aff_buf, aff_sum_buf, cap_idx_t = grp
                if u_routed is not None and r_counts_t is not None:
                    # Reuse u_routed in-place when sensitivity doesn't need it and interm is already fp16
                    if sens is None and not interm_fp32 and (not self.gated or self.activation_fn != "swiglu_softcap"):
                        a_routed = u_routed
                    else:
                        a_routed = torch.empty((u_routed.shape[0], interm_n), dtype = torch.half, device = xc.device)
                    if self.gated:
                        self.activation_fn_call(g_routed, u_routed, a_routed, self.act_limit)
                    else:
                        self.activation_fn_call(u_routed, u_routed, a_routed, self.act_limit)
                    fin_r = torch.isfinite(a_routed).all(dim = 1)
                    w_fin = torch.where(fin_r, w_aff_all.to(torch.float).clamp_min(0), w_aff_all.new_zeros((), dtype = torch.float))
                    w_pos = fin_r & (w_fin > 0)
                    # Zero non-finite / zero-weight rows before scaling in-place (avoids 0 * inf = nan and saves ~2x peak VRAM)
                    scale = torch.where(w_pos, w_fin.sqrt(), w_fin.new_zeros(())).unsqueeze(1).to(a_routed.dtype)
                    a_routed.masked_fill_(~w_pos.unsqueeze(1), 0)
                    a_routed.mul_(scale)
                    ends = torch.cumsum(r_counts_t, dim = 0)
                    starts = ends - r_counts_t
                    if cap_idx_t is not None:
                        starts_c = starts.index_select(0, cap_idx_t)
                        ends_c = ends.index_select(0, cap_idx_t)
                        accumulate_grouped_(h_aff_buf, a_routed, starts_c, ends_c)
                        all_sums = torch.zeros((len(experts),), dtype = torch.float, device = xc.device)
                        all_sums.scatter_add_(0, exp_all, w_fin)
                        aff_sum_buf.add_(all_sums.index_select(0, cap_idx_t))
                        del starts_c, ends_c, all_sums
                    else:
                        accumulate_grouped_(h_aff_buf, a_routed, starts, ends)
                        aff_sum_buf.scatter_add_(0, exp_all, w_fin)
                    del a_routed, fin_r, w_pos, w_fin, scale, starts, ends
                    if sens is None:
                        u_routed = None
        else:
            r_off = 0
            for j, e in enumerate(experts):
                down = self.downs[e]
                need_down_cap = bool(down.qmap and (pass_qmaps is None or down.qmap in pass_qmaps))
                cnt = r_counts[j] if r_counts is not None else 0
                if not need_down_cap and (not need_routed_out or cnt == 0):
                    r_off += cnt
                    continue
                if not need_down_cap and need_routed_out and cnt > 0:
                    rt = tok_all[r_off : r_off + cnt]
                    xr = x.index_select(0, rt)
                    u = self.ups[e].forward(xr, no_cap_params)
                    if self.gated:
                        g = self.gates[e].forward(xr, no_cap_params)
                        a = u if self.interm_dtype == torch.half else torch.empty_like(u, dtype = torch.half)
                        self.activation_fn_call(g, u, a, self.act_limit)
                    else:
                        a = self.gateless_act(u)
                        if a.dtype != torch.half:
                            a = a.half()
                    yr = down.forward(a, no_cap_params)
                    yr.mul_(w_routed_all[r_off : r_off + cnt].unsqueeze(1).to(yr.dtype))
                    _index_accum(routed_out, rt, yr)
                    r_off += cnt
                    continue

                u = self.ups[e].forward(x, no_cap_params)
                if self.gated:
                    g = self.gates[e].forward(x, no_cap_params)
                    if sens is not None and cnt:
                        if g_routed is None:
                            total_r = tok_all.shape[0]
                            g_routed = torch.empty((total_r, g.shape[-1]), dtype = g.dtype, device = g.device)
                            u_routed = torch.empty((total_r, u.shape[-1]), dtype = u.dtype, device = u.device)
                        rt = tok_all[r_off : r_off + cnt]
                        torch.index_select(g, 0, rt, out = g_routed[r_off : r_off + cnt])
                        torch.index_select(u, 0, rt, out = u_routed[r_off : r_off + cnt])
                    a = u if self.interm_dtype == torch.half else torch.empty_like(u, dtype = torch.half)
                    self.activation_fn_call(g, u, a, self.act_limit)
                else:
                    a = self.gateless_act(u)
                    if a.dtype != torch.half:
                        a = a.half()
                if a.shape[-1] < down.in_features:
                    a = F.pad(a, (0, down.in_features - a.shape[-1]))
                if need_routed_out and cnt > 0:
                    rt = tok_all[r_off : r_off + cnt]
                    ar = a.index_select(0, rt)
                    yr = down.forward(ar, no_cap_params)
                    yr.mul_(w_routed_all[r_off : r_off + cnt].unsqueeze(1).to(yr.dtype))
                    _index_accum(routed_out, rt, yr)
                if need_down_cap:
                    if aff_w is not None:
                        params["capture_row_w"] = aff_w[:, e]
                    try:
                        down.capture_H(a, params, bad_rows_out = down_bad[j : j + 1])
                    finally:
                        params.pop("capture_row_w", None)
                    if cap[down.qmap]["first_key"] == down.key:
                        down_slots.append((j, down.qmap))
                r_off += cnt

        if down_slots:
            bad_list = down_bad.tolist()
            for j, qmap in down_slots:
                c = T - bad_list[j]
                if c:
                    cap[qmap]["count"] += c

        if sens is not None and g_routed is not None:
            capture_out_sensitivity_batched(
                sens,
                [self.gates[e] for e in experts],
                [self.ups[e] for e in experts],
                [self.downs[e] for e in experts],
                g_routed, u_routed, exp_all, r_counts,
                self.activation_fn, self.act_limit, w_all, self.act_limit2,
            )


    def _can_capture_cpp(self, x, experts, aff_w, routed_out = None) -> bool:
        """True when ext.moe_capture_experts can run the capture loop in C++ without Python overhead."""
        return self._capture_cpp_info(x, experts, aff_w, routed_out) is not None


    def _capture_cpp_info(self, x, experts, aff_w, routed_out = None):
        """Return (packed_ug, packed_down, up_meta, up_gs, down_meta, down_gs) when
        ext.moe_capture_experts can run the capture loop in C++ without Python overhead,
        or None to fall back to Python."""
        if not experts or x.dim() != 2 or x.dtype != torch.half or x.device.type != "cuda":
            return None
        if self.gated:
            if self.activation_fn not in ("silu", "gelu", "relu2", "swiglu_oai", "swiglu_softcap"):
                return None
        else:
            if self.activation_fn not in ("relu2", "clamped_relu2"):
                return None
        if self.interm_dtype not in (torch.half, torch.float):
            return None
        from .quant.fp16 import LinearFP16, LinearFP16Packed
        interm_n = self.ups[experts[0]].out_features
        if interm_n <= 0 or interm_n > 4096:
            return None
        in_f = x.shape[-1]

        def check_proj_group(linears, exp_in, exp_out, exp_dtype):
            first_type = type(linears[0].inner)
            if first_type not in (LinearFP16, LinearFP16Packed):
                return None
            is_packed = first_type is LinearFP16Packed
            meta = None
            gs = 1.0
            for l in linears:
                inn = l.inner
                if (type(inn) is not first_type or l.in_features != exp_in or l.out_features != exp_out or
                    l.lora_a_tensors or l.pre_scale != 1.0 or l.softcap != 0.0 or l.post_scale != 1.0 or
                    (l.out_dtype or torch.half) != exp_dtype or
                    (l.trim_padded_out and l.out_features != l.out_features_unpadded)):
                    return None
                if is_packed:
                    if len(inn.segments) != 1:
                        return None
                    seg = inn.segments[0]
                    if seg.col0 != 0 or seg.packed.device != x.device:
                        return None
                    if seg.scale is not None and seg.scale.device != x.device:
                        return None
                    if inn.bias is not None and inn.bias.device != x.device:
                        return None
                    m = [int(seg.fmt), 1 if seg.src_transposed else 0, int(seg.br), int(seg.bc)]
                    if meta is None:
                        meta = m
                        gs = float(inn.global_scale)
                    elif m != meta or float(inn.global_scale) != gs:
                        return None
                else:
                    if inn._pinned_store is not None or inn.weight.device != x.device or inn.weight.dtype != torch.half:
                        return None
            return is_packed, (meta or []), gs

        ug_linears = [self.ups[e] for e in experts] + ([self.gates[e] for e in experts] if self.gated else [])
        ug_res = check_proj_group(ug_linears, in_f, interm_n, self.interm_dtype)
        if ug_res is None:
            return None
        packed_ug, up_meta, up_gs = ug_res

        for e in experts:
            if self.downs[e].in_features != interm_n:
                return None

        packed_down, down_meta, down_gs = False, [], 1.0
        if routed_out is not None:
            if routed_out.dim() != 2 or routed_out.dtype != torch.float or routed_out.device != x.device:
                return None
            out_f = routed_out.shape[1]
            d_linears = [self.downs[e] for e in experts]
            # Allow down.out_dtype to be fp16 or fp32 (run_linear writes directly into fp32 y_r_buf)
            first_type = type(d_linears[0].inner)
            if first_type not in (LinearFP16, LinearFP16Packed):
                return None
            packed_down = first_type is LinearFP16Packed
            down_meta_chk = None
            for l in d_linears:
                inn = l.inner
                if (type(inn) is not first_type or l.in_features != interm_n or l.out_features != out_f or
                    l.lora_a_tensors or l.pre_scale != 1.0 or l.softcap != 0.0 or l.post_scale != 1.0 or
                    (l.trim_padded_out and l.out_features != l.out_features_unpadded)):
                    return None
                if packed_down:
                    if len(inn.segments) != 1:
                        return None
                    seg = inn.segments[0]
                    if seg.col0 != 0 or seg.packed.device != x.device:
                        return None
                    if seg.scale is not None and seg.scale.device != x.device:
                        return None
                    if inn.bias is not None and inn.bias.device != x.device:
                        return None
                    m = [int(seg.fmt), 1 if seg.src_transposed else 0, int(seg.br), int(seg.bc)]
                    if down_meta_chk is None:
                        down_meta_chk = m
                        down_gs = float(inn.global_scale)
                    elif m != down_meta_chk or float(inn.global_scale) != down_gs:
                        return None
                else:
                    if inn._pinned_store is not None or inn.weight.device != x.device or inn.weight.dtype != torch.half:
                        return None
            down_meta = down_meta_chk or []

        return packed_ug, packed_down, up_meta, up_gs, down_meta, down_gs


    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.e_score_correction_bias is not None:
            t[f"{self.key}.{self.e_score_correction_bias_key}"] = self.e_score_correction_bias.contiguous()
        if self.e_score_bias_vl is not None:
            t[f"{self.key}.{self.e_score_bias_vl_key}"] = self.e_score_bias_vl.contiguous()
        if self.tid2eid is not None:
            t[f"{self.key}.{self.tid2eid_key}"] = self.tid2eid.contiguous()
        if self.per_expert_scale is not None:
            t[f"{self.key}.{self.per_expert_scale_key}"] = self.per_expert_scale.contiguous()
        return t


    def shared_coop_ok(self) -> bool:
        """The shared expert can run as a one-expert fused decode launch: an EXL3 GatedMLP with a
        single slice, 128-aligned widths and an activation the fused kernels implement, merged
        without a post-norm at the residual width. Under TP such a shared expert is placed whole
        on one rank (the fused kernels tile the intermediate width in 128s and a split slice
        would rarely stay aligned), whose launch is the only one contributing it."""
        se = self.shared_experts
        if not _moe_shared_coop or se is None or not isinstance(se, GatedMLP):
            return False
        if self.shared_experts_post_norm is not None or self.latent_in is not None or self.alt_residual_channel:
            return False
        if len(se.gates) != 1 or len(se.ups) != 1 or len(se.downs) != 1:
            return False
        if se.activation_fn not in ("silu", "gelu", "relu2"):
            return False
        g, u, d = se.gates[0], se.ups[0], se.downs[0]
        def quantized(l):
            if l.quant_type is not None:
                return l.quant_type == "exl3"
            return self.config is not None and self.config.stc.has_tensor(f"{l.key}.trellis")
        if not (quantized(g) and quantized(u) and quantized(d)):
            return False
        return g.in_features % 128 == 0 and g.out_features % 128 == 0 and d.out_features % 128 == 0 \
            and self.hidden_size <= d.out_features

    def tp_prefill_bound(self, tokens: int, s: int, channels: int, tensor_split: bool) -> int:
        """Prefill transients on a TP rank holding s of channels, the same bound the layer-split
        loader reserves (prefill_worst_case_parts) but taken from config shapes, since the TP split
        is planned before load. Expert split: this rank's share of the assignments on full-width
        experts (a hot expert beyond that share is covered only by the reserve). Tensor split: every
        assignment, on experts holding this rank's intermediate slice"""
        h = self.expert_size
        if s == 0:
            return tokens * h * torch.float.itemsize  # empty slice: zeroed accumulator only
        top_k = self.num_experts_per_tok
        if tensor_split:
            a, interm = tokens * top_k, s * 128
        else:
            a, interm = -(-tokens * top_k * s // channels), self.intermediate_size_padded
        # Whether the batched reconstruct tier will be available is assumed from the tensors
        # being EXL3 rather than checked (_batch_recon_layer needs the loaded layer)
        batched = BATCH_RECON and self.config.stc.has_tensor(f"{self.ups[0].key}.trellis")
        recon_dims = (
            (h, interm) if self.gated else None, (h, interm), (interm, h),
            self.interm_dtype == torch.float
        ) if batched else None
        f_rows = max(TEMP_ROWS_FUSED, FUSED_ROWS_WIDE) if MOE_MTILE else TEMP_ROWS_FUSED
        return sum(self._prefill_bound(tokens, a, interm, recon_dims, fused_rows = f_rows))

    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        storage = 0
        if self.shared_gate:
            storage += self.shared_gate.storage_size()
        for g in self.gates: storage += g.storage_size()
        for u in self.ups: storage += u.storage_size()
        for d in self.downs: storage += d.storage_size()
        # The latent projections are replicated on every rank, and so is the routing gate (with
        # its transposed and int8 copies, see block_sparse_mlp_routing._gate_t)
        storage_d = 3 * self.routing_gate.storage_size() if self.routing_gate is not None else 0
        if self.latent_in is not None:
            storage_d += self.latent_in.storage_size() + self.latent_out.storage_size()
        # Routing selection plus the argsort / sorted token, weight / inverse order index tensors
        overhead_d = self.num_experts_per_tok * 48
        recons = max(
            self.gates[0].recons_size() if self.gated else 0,
            self.ups[0].recons_size(),
            self.downs[0].recons_size()
        )
        use_tp_split = options.get("moe_tensor_split", False)
        tpa = MoETPAllocation(
            module = self,
            tensor_split = use_tp_split,
            key = self.key,
            channel_width = 128 if use_tp_split else 1,
            channel_unit = "channels" if use_tp_split else "experts",
            storage_per_device = storage_d,
            storage_to_split = storage,
            overhead_per_device = overhead_d,
            recons_temp = recons,
            channels_to_split = self.ups[0].out_features // 128 if use_tp_split else self.num_experts,
            limit_key = "moe"
        )
        tpa_list = [tpa]
        if self.shared_experts:
            sh = self.shared_experts.make_tp_allocation(options)
            if self.routed_latent_norm is not None and isinstance(self.shared_experts, GatedMLP):
                # routed_latent_norm reduces routed outputs in latent space ahead of shared_experts;
                # replicating the small shared_experts MLP on every rank eliminates a second
                # full-width all_reduce per MoE layer.
                tpa.storage_per_device += sum(t.storage_per_device + t.storage_to_split for t in sh)
            else:
                if self.shared_coop_ok():
                    for t in sh:
                        t.max_devices = 1
                tpa_list += sh
        return tpa_list


    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."

        def _export(child):
            nonlocal producer
            return child.tp_export(plan, producer) if child is not None else None

        return {
            "cls": BlockSparseMLP,
            "kwargs": {
                "key": self.key,
                "hidden_size": self.hidden_size,
                "latent_size": self.latent_size,
                "intermediate_size": self.intermediate_size,
                "activation_fn": self.activation_fn,
                "num_experts": self.num_experts,
                "num_experts_per_tok": self.num_experts_per_tok,
                "interm_dtype": self.interm_dtype,
                "interm_div": self.interm_div,
                "router_type": self.router_type,
                "router_dtype": self.router_dtype,
                # The constructor folds interm_div into the routing scale again on import, so
                # send the pre-fold value (the expert tensors arrive already rescaled)
                "routed_scaling_factor": self.routed_scaling_factor / self.interm_div
                    if (self.interm_div != 1.0 and self.router_type != "std") else self.routed_scaling_factor,
                "n_group": self.n_group,
                "topk_group": self.topk_group,
                "act_limit": self.act_limit,
                "act_limit2": self.act_limit2,
                "alt_residual_channel": self.alt_residual_channel,
                "key_tid2eid": self.tid2eid_key,
                "key_e_score_bias_vl": self.e_score_bias_vl_key,
            },
            # Hash-MoE bootstrap layers (DeepSeek-V4): frozen token->experts table, needed
            # wherever routing runs (the output device, like the routing gate)
            "tid2eid": producer.send(self.tid2eid) if self.tid2eid is not None else None,
            "routing_gate": _export(self.routing_gate),
            "shared_gate": _export(self.shared_gate),
            "latent_in": _export(self.latent_in),
            "latent_out": _export(self.latent_out),
            "e_score_correction_bias": producer.send(self.e_score_correction_bias),
            "e_score_bias_vl": producer.send(self.e_score_bias_vl) if self.e_score_bias_vl is not None else None,
            "per_expert_scale": producer.send(self.per_expert_scale),
            "gates": [_export(self.gates[i]) for i in range(self.num_experts)] if self.gated else None,
            "ups": [_export(self.ups[i]) for i in range(self.num_experts)],
            "downs": [_export(self.downs[i]) for i in range(self.num_experts)],
            "shared_experts": self.shared_experts.tp_export(plan, producer) \
                if self.shared_experts is not None else None,
            "shared_experts_post_norm": _export(self.shared_experts_post_norm),
            "router_pre_norm": _export(self.router_pre_norm),
            "routed_pre_norm": _export(self.routed_pre_norm),
            "routed_latent_norm": _export(self.routed_latent_norm),
            "routed_post_norm": _export(self.routed_post_norm),
            "device": self.device,
        }


    @staticmethod
    def tp_import(local_context, exported, plan, **kwargs):
        consumer = local_context["consumer"]
        key = exported["kwargs"]["key"]
        device = local_context["device"]
        output_device = local_context["output_device"]
        first, last, unit = plan[key]

        def _import(name):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import(local_context, exported[name], plan) \
                if exported.get(name) else None

        def _import_no_reduce(name):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import(local_context, exported[name], plan, skip_reduction = True) \
                if exported.get(name) else None

        def _import_i(name, i):
            nonlocal exported, plan
            return exported[name][i]["cls"].tp_import(local_context, exported[name][i], plan) \
                if exported.get(name) else None

        def _import_i_split(name, i, split):
            nonlocal exported, plan
            return exported[name][i]["cls"].tp_import_split(local_context, exported[name][i], plan, split) \
                if exported.get(name) else None

        # Gateless experts (NemotronH) export gates as None; the local module gets an empty
        # gates list so the ctor derives gated = False
        gated = exported.get("gates") is not None

        # Replicated routing: every rank holds the gate and routes for itself (no selection
        # broadcast); the residual stream is rank-identical by construction of the deterministic
        # paths, so the selections agree. The check tool keeps the broadcast for comparison
        replicate = exported["kwargs"]["router_type"] in _replicated_router_types and not _routing_check

        # Tensor parallel
        if unit == "channels":
            num_local_experts = exported["kwargs"]["num_experts"]
            gu_split = (True, first, last)
            d_split = (False, first, last)
            exported["kwargs"]["intermediate_size"] = last - first
            gates = [_import_i_split("gates", i, gu_split) for i in range(num_local_experts)] if gated else []
            ups = [_import_i_split("ups", i, gu_split) for i in range(num_local_experts)]
            downs = [_import_i_split("downs", i, d_split) for i in range(num_local_experts)]
            routing_first = 0
            routing_last = num_local_experts

        # Expert parallel
        elif unit == "experts":
            num_local_experts = last - first
            gates = [_import_i("gates", i) for i in range(first, last)] if gated else []
            ups = [_import_i("ups", i) for i in range(first, last)]
            downs = [_import_i("downs", i) for i in range(first, last)]
            routing_first = first
            routing_last = last

        else:
            assert False

        # A shared expert placed whole on one rank (allocation max_devices = 1, see
        # shared_coop_ok) is absent on the others: its contribution enters the reduction from
        # the owner alone
        sh_present = True
        sh_replicated = False
        if exported.get("shared_experts") is not None:
            sh_key = exported["shared_experts"]["kwargs"]["key"]
            if sh_key in plan:
                sh_first, sh_last, _ = plan[sh_key]
                sh_present = sh_last > sh_first
            else:
                sh_replicated = True
        module = BlockSparseMLP(
            config = None,
            **exported["kwargs"],
            num_local_experts = num_local_experts,
            gates = gates,
            ups = ups,
            downs = downs,
            shared_experts = _import_no_reduce("shared_experts") if sh_present else None,
            shared_gate = _import("shared_gate") if sh_present else None,
            latent_in = _import("latent_in"),
            latent_out = _import("latent_out"),
            routing_gate = _import("routing_gate") if (replicate or device == output_device or _routing_check) else None,
            routing_first = routing_first,
            routing_last = routing_last,
            routing_device = None if replicate else output_device,
            shared_experts_post_norm = _import("shared_experts_post_norm"),
            router_pre_norm = _import("router_pre_norm"),
            routed_pre_norm = _import("routed_pre_norm"),
            routed_latent_norm = _import("routed_latent_norm"),
            routed_post_norm = _import("routed_post_norm"),
        )

        module.device = device
        module.e_score_correction_bias = consumer.recv(exported["e_score_correction_bias"], cuda = True)
        if exported.get("e_score_bias_vl") is not None:
            module.e_score_bias_vl = consumer.recv(exported["e_score_bias_vl"], cuda = True)
        module.per_expert_scale = consumer.recv(exported["per_expert_scale"], cuda = True)
        if exported.get("tid2eid") is not None and (replicate or device == output_device):
            module.tid2eid = consumer.recv(exported["tid2eid"], cuda = True)
        if unit == "channels" or num_local_experts > 0:
            module.load_local()
        if module.routing_gate is not None:
            module.load_routing()
        if not kwargs.get("skip_reduction"):
            module.tp_reduce = True
            # Routed and shared experts are allocated separately; only when one rank owns both
            # is the trailing collective a plain broadcast
            module.has_shared_experts = exported.get("shared_experts") is not None
            module.shared_tp_replicated = sh_replicated
            module.routed_tp_owner = module.tp_single_owner(local_context, key)
            owner_keys = [key]
            if module.has_shared_experts and not sh_replicated:
                sh_key = exported["shared_experts"]["kwargs"]["key"]
                module.shared_tp_owner = module.tp_single_owner(local_context, sh_key)
                owner_keys.append(sh_key)
            module.tp_owner = module.tp_single_owner(local_context, *owner_keys)
        return module
