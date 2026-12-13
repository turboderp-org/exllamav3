from __future__ import annotations
from typing_extensions import override
import torch
from ..model.config import Config, no_default
from ..model.model import Model
from ..modules import Embedding, RMSNorm, Linear, GatedMLP, BlockSparseMLP, TransformerBlock, \
    HyperConnection, ExpandStreams, HyperHead
from ..modules.module import Module
from ..modules.dsv4 import DSV4Attention, DSV4Compressor
from ..modules.ernie_dsa import Ernie5_5DSAAttention
from ..modules.attn import prepare_for_attn
from ..modules.block_sparse_mlp_routing import RoutingCFG
from ..ext import exllamav3_ext as ext
from ..util.device_copy import to_device
from ..util.rope import RopeSettings, RopeStyle
from ..util.tensor import g_tensor_cache

# ERNIE-5.5-Flash-Preview (ernie5_5_moe): DeepSeek-V4-hybrid attention (HCA layers +
# DSA/MLA layers), mHC hyper-connection residual streams, latent MoE with split-feature
# dual routing, situ activation, multimax head. Checkpoint uses the HF-style namespace
# with a "model." prefix (embed_tokens / layers.N.self_attn / block_sparse_moe / ...),
# root-level lm_head.weight, and a few quirks called out below. Reference
# implementation: the vLLM-ERNIE plugin (vllm_ernie.models.ernie5_5).

_RATIO_TO_TYPE = {-2: "dsa", 128: "hca"}


def dequant_fp8_blocks(weight: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """FP8 E4M3 blockwise (128x128 grid, F32 weight_scale_inv) -> fp16."""
    ws = weight.shape
    ss = scale_inv.shape
    assert len(ws) == len(ss) == 2
    assert all(s == (w + 127) // 128 for w, s in zip(ws, ss)), \
        f"fp8 scale grid {tuple(ss)} does not cover a {tuple(ws)} weight in 128x128 blocks"
    if all(w == s * 128 for w, s in zip(ws, ss)):
        weight = weight.view(ss[0], 128, ss[1], 128)
        scale_inv = scale_inv.view(ss[0], 1, ss[1], 1)
    else:
        scale_inv = scale_inv.repeat_interleave(128, 0)[:ws[0]].repeat_interleave(128, 1)[:, :ws[1]]
    return (weight.float() * scale_inv).view(ws).half()


def _wo_a_dequant(stc, fkey, device):
    """fdequant reader for the fused HCA wo_a tensor: the checkpoint stores it without a
    .weight suffix (renamed by get_tensor_name_fixes) with a blockwise FP8 scale."""
    weight = stc.get_tensor(fkey + ".weight", device, no_defer = True)
    scale_inv = stc.get_tensor(fkey + ".weight_scale_inv", device, no_defer = True)
    return dequant_fp8_blocks(weight, scale_inv)


class Ernie5_5Config(Config):
    arch_string = "Ernie5_5_MoeForCausalLM"

    def __init__(
        self,
        directory: str,
        model_classes: dict | None = None,
        **kwargs,
    ):
        from .ernie5_5_mtp import Ernie5_5MTPModel
        super().__init__(
            directory,
            model_classes or {"text": Ernie5_5Model, "mtp": Ernie5_5MTPModel},
            **kwargs
        )

        # HCA attention (head_dim 512, 64 heads)
        self.hidden_size = self.read_cfg(int, "hidden_size", no_default)
        self.num_q_heads = self.read_cfg(int, "num_attention_heads", no_default)
        self.head_dim = self.read_cfg(int, "head_dim", 512)
        self.qk_rope_head_dim = self.read_cfg(int, "qk_rope_head_dim", 64)
        self.q_lora_rank = self.read_cfg(int, "q_lora_rank", no_default)
        self.o_groups = self.read_cfg(int, "o_groups", 8)
        self.o_lora_rank = self.read_cfg(int, "o_lora_rank", 1024)
        self.sliding_window = self.read_cfg(int, "sliding_window", 128)
        self.index_n_heads = self.read_cfg(int, "index_n_heads", 64)
        self.index_head_dim = self.read_cfg(int, "index_head_dim", 128)
        self.index_topk = self.read_cfg(int, "index_topk", 2048)

        # DSA/MLA layers (hybrid_mla_*)
        self.mla_num_heads = self.read_cfg(int, "hybrid_mla_num_attention_heads", self.num_q_heads)
        self.mla_kv_lora_rank = self.read_cfg(int, "hybrid_mla_kv_lora_rank", 512)
        self.mla_q_lora_rank = self.read_cfg(int, "hybrid_mla_q_lora_rank", 1024)
        self.mla_qk_nope_head_dim = self.read_cfg(int, "hybrid_mla_qk_nope_head_dim", 192)
        self.mla_qk_rope_head_dim = self.read_cfg(int, "hybrid_mla_qk_rope_head_dim", 64)
        self.mla_v_head_dim = self.read_cfg(int, "hybrid_mla_v_head_dim", 256)

        # Layer schedule: compress_ratios per layer (-2 = DSA/MLA, 128 = HCA)
        self.num_hidden_layers = self.read_cfg(int, "num_hidden_layers", no_default)
        self.first_k_dense_replace = self.read_cfg(int, "first_k_dense_replace", 1)
        ratios = self.read_cfg(list, "compress_ratios", None)
        assert ratios is not None and len(ratios) >= self.num_hidden_layers, \
            "Ernie5_5: compress_ratios required"
        self.compress_ratios = ratios[:self.num_hidden_layers]
        self.layer_types = [self.layer_type(r) for r in self.compress_ratios]

        # mHC
        self.hc_mult = self.read_cfg(int, "hc_mult", 4)
        self.hc_sinkhorn_iters = self.read_cfg(int, "hc_sinkhorn_iters", 20)
        self.hc_eps = self.read_cfg(float, "hc_eps", 1e-6)

        # MoE
        self.assert_cfg(str, "scoring_func", "sigmoid", optional = True)
        self.assert_cfg(str, "topk_method", "noaux_tc", optional = True)
        self.moe_intermediate_size = self.read_cfg(int, "moe_intermediate_size", no_default)
        self.moe_latent_size = self.read_cfg(int, "moe_latent_size", no_default)
        self.num_experts = self.read_cfg(int, "n_routed_experts", no_default)
        self.num_experts_per_tok = self.read_cfg(int, "num_experts_per_tok", no_default)
        self.num_shared_experts = self.read_cfg(int, "n_shared_experts", 1)
        self.routed_scaling_factor = self.read_cfg(float, "routed_scaling_factor", 1.0)
        self.intermediate_size = self.read_cfg(int, "intermediate_size", no_default)

        # Norms / rope / activation
        self.rms_norm_eps = self.read_cfg(float, "rms_norm_eps", 1e-6)
        self.rope_theta = self.read_cfg(float, "rope_theta", 10000.0)
        self.compress_rope_theta = self.read_cfg(float, "compress_rope_theta", 160000.0)
        self.rope_scaling = self.read_cfg(dict, "rope_scaling", None)
        self.activation_situ_beta = self.read_cfg(float, "activation_situ_beta", 4.0)
        self.activation_situ_linear_beta = self.read_cfg(float, "activation_situ_linear_beta", 25.0)
        self.tie_word_embeddings = self.read_cfg(bool, "tie_word_embeddings", False)

        # Bundled DSpark drafter (model.mtp.* namespace)
        self.dspark_block_size = self.read_cfg(int, "dspark_block_size", 0)
        self.dspark_noise_token_id = self.read_cfg(int, "dspark_noise_token_id", 0)
        self.dspark_markov_rank = self.read_cfg(int, "dspark_markov_rank", 256)
        self.dspark_target_layer_ids = self.read_cfg(list, "dspark_target_layer_ids", [])
        # Generator drafter convention (dflash flow): block_size counts the seed position
        self.block_size = self.dspark_block_size + 1
        n_mtp = 0
        while any(
            self.stc.has_tensor(f"model.mtp.{n_mtp}.self_attn.linear_kv_proj.{t}")
            for t in ("weight", "trellis")
        ):
            n_mtp += 1
        self.num_mtp_layers = n_mtp
        if self.num_mtp_layers == 0 or self.dspark_block_size == 0:
            self.model_classes.pop("mtp", None)

    def layer_type(self, ratio: int) -> str:
        assert ratio in _RATIO_TO_TYPE, f"Ernie5_5: unsupported compress_ratio {ratio}"
        return _RATIO_TO_TYPE[ratio]

    @override
    def get_tensor_name_fixes(self):
        # The fused HCA wo_a tensor ships without a .weight suffix (and its scale as
        # linear_o_group_proj_scale_inv); rename both so the fused-frange Linear path and
        # the fdequant reader find them
        return {
            "linear_o_group_proj_scale_inv": "linear_o_group_proj.weight_scale_inv",
            "linear_o_group_proj": "linear_o_group_proj.weight",
        }


class ErnieHyperConnection(HyperConnection):
    """mHC site with ERNIE checkpoint names: mapping_proj.weight (stored transposed),
    bias, and the three alpha scalars (pre, post, res -> scale[0..2])."""

    @override
    def load(self, device: torch.device, **kwargs):
        Module.load(self, device, **kwargs)
        stc = self.config.stc
        fn = stc.get_tensor(
            f"{self.key}.mapping_proj.weight", device, no_defer = True, arena = False
        ).float()
        # checkpoint (H * hidden, (2 + H) * H) -> exl3 ((2 + H) * H, H * hidden)
        self.fn = fn.t().contiguous()
        self.base = stc.get_tensor(
            f"{self.key}.bias", device, no_defer = True, arena = False
        ).float().contiguous()
        pre = stc.get_tensor(f"{self.key}.alpha_pre", device, no_defer = True, arena = False).float()
        post = stc.get_tensor(f"{self.key}.alpha_post", device, no_defer = True, arena = False).float()
        res = stc.get_tensor(f"{self.key}.alpha_res", device, no_defer = True, arena = False).float()
        self.scale = torch.stack((pre.reshape(()), post.reshape(()), res.reshape(()))).contiguous()

    @override
    def get_tensors(self):
        return {
            f"{self.key}.mapping_proj.weight": self.fn.t().contiguous(),
            f"{self.key}.bias": self.base.contiguous(),
            f"{self.key}.alpha_pre": self.scale[0].reshape(()).contiguous(),
            f"{self.key}.alpha_post": self.scale[1].reshape(()).contiguous(),
            f"{self.key}.alpha_res": self.scale[2].reshape(()).contiguous(),
        }


class ErnieHeadContract(HyperHead):
    """mHC head contract: H residual streams -> one hidden state. Identical math to
    HyperHead, with the checkpoint's transposed (H * hidden, H) hc_head_fn layout."""

    def __init__(
        self,
        config: Config,
        key: str,
        hc_mult: int,
        rms_norm_eps: float,
        hc_eps: float,
    ):
        super().__init__(
            config = config,
            key = key,
            hc_mult = hc_mult,
            rms_norm_eps = rms_norm_eps,
            hc_eps = hc_eps,
        )

    @override
    def load(self, device: torch.device, **kwargs):
        Module.load(self, device, **kwargs)
        stc = self.config.stc
        fn = stc.get_tensor(f"{self.key}_fn", device, no_defer = True, arena = False).float()
        # checkpoint (H * hidden, H) -> exl3 (H, H * hidden)
        self.fn = fn.t().contiguous()
        self.base = stc.get_tensor(f"{self.key}_base", device, no_defer = True, arena = False).float().contiguous()
        self.scale = stc.get_tensor(f"{self.key}_scale", device, no_defer = True, arena = False).float().reshape(1).contiguous()

    @override
    def get_tensors(self):
        return {
            f"{self.key}_fn": self.fn.t().contiguous(),
            f"{self.key}_base": self.base.contiguous(),
            f"{self.key}_scale": self.scale.contiguous(),
        }


class Ernie5_5HCAAttention(DSV4Attention):
    """
    ERNIE 5.5 HCA layers: DSV4Attention with the module key pointed at the checkpoint's
    core_attention namespace (so the compressor and attn_sink resolve natively), all other
    projections passed in prebuilt with their ERNIE names, and the two ERNIE additions:

      - o_gate: Linear(q_lora -> o_groups * o_lora_rank), sigmoid gate multiplied into the
        wo_b input
      - VHA postmix: rank-16 head mixing m = I + V @ U^T on the full head axis, applied to
        the grouped attention output before the o projections (commutes with the de-rotation
        the attention epilogue already applied: derot is per-dim and per-head-identical)
    """

    def __init__(
        self,
        config: Config,
        key: str,
        layer_idx: int,
        attn_key: str,
        o_gate: Linear | None = None,
        **kwargs
    ):
        super().__init__(config = config, key = key, layer_idx = layer_idx, **kwargs)
        self.attn_key = attn_key
        self.o_gate = o_gate
        self.vha_u = None
        self.vha_v = None
        self.vha_mix = None
        self.vha_mix_h = None
        self.vha_tp_rank = 0   # > 0 when VHA is sharded across TP ranks (low-rank U/V all-reduce)
        if o_gate is not None:
            o_gate.q_half_bits = False
            self.register_submodule(o_gate)

        # The checkpoint's compressor lives under core_attention with ERNIE names
        # (linear_wkv / linear_wgate / norm), so the default-probe compressor built by
        # super() is swapped for one with prebuilt children before anything loads
        if self.compressor is not None:
            stale = set(self.compressor.modules())
            self.modules = [m for m in self.modules if m not in stale]
            shb = self.q_priority - 2
            comp_qmap = kwargs.get("qmap")
            self.compressor = DSV4Compressor(
                self,
                f"{self.key}.compressor",
                self.head_dim,
                self.compress_rate,
                overlapping = False,
                qmap = comp_qmap,
                select_hq_bits = shb,
                wkv = Linear(
                    config, f"{self.key}.compressor.linear_wkv", config.hidden_size, self.head_dim,
                    qmap = comp_qmap, out_dtype = torch.half, trim_padded_out = True,
                    select_hq_bits = shb,
                ),
                wgate = Linear(
                    config, f"{self.key}.compressor.linear_wgate", config.hidden_size, self.head_dim,
                    qmap = comp_qmap, out_dtype = torch.half, trim_padded_out = True,
                    select_hq_bits = shb,
                ),
                norm = RMSNorm(config, f"{self.key}.compressor.norm", config.rms_norm_eps),
            )
            for m in self.compressor.modules():
                m.q_half_bits = False
                self.register_submodule(m)

    @override
    def _allow_bc_dsa(self) -> bool:
        # C++ BC_DSV4Attention / BC_DSV4BatchAttention natively handle local vha_mix + o_gate;
        # decline only if VHA is sharded across TP ranks (vha_tp_rank > 0).
        return self.vha_tp_rank == 0

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        u = stc.get_tensor(
            f"{self.attn_key}.vha_postmix_U", device,
            no_defer = True, allow_bf16 = True, arena = False, optional = True,
        )
        v = stc.get_tensor(
            f"{self.attn_key}.vha_postmix_V", device,
            no_defer = True, allow_bf16 = True, arena = False, optional = True,
        )
        if u is not None and v is not None:
            self.vha_u = u.contiguous()
            self.vha_v = v.contiguous()
            m = v.float() @ u.float().t()
            m = m + torch.eye(m.shape[0], dtype = torch.float, device = device)
            self.vha_mix = m.contiguous()
            self.vha_mix_h = self.vha_mix.half().contiguous()

    @override
    def unload(self):
        super().unload()
        self.vha_u = None
        self.vha_v = None
        self.vha_mix = None
        self.vha_mix_h = None

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.vha_u is not None and self.vha_v is not None:
            t[f"{self.attn_key}.vha_postmix_U"] = self.vha_u.contiguous()
            t[f"{self.attn_key}.vha_postmix_V"] = self.vha_v.contiguous()
        return t

    @override
    def _after_q_res(self, q_res: torch.Tensor, params: dict):
        if self.o_gate is not None:
            gate = torch.sigmoid(self.o_gate.forward(q_res, params, out_dtype = torch.half))
            params[f"ernie_o_gate:{self.key}"] = [gate]

    @override
    def _project_qkv(self, x, params, position, positions = None):
        q_res, q, kv = super()._project_qkv(x, params, position, positions)
        if self.o_gate is not None:
            gate = torch.sigmoid(self.o_gate.forward(q_res, params, out_dtype = torch.half))
            # _forward_nc iterates b = 0..bsz-1 calling _project_o_grouped(out.unsqueeze(1))
            # once per batch item, so queue one (1, seq, width) slice per batch item
            params[f"ernie_o_gate:{self.key}"] = [gate[b:b + 1] for b in range(gate.shape[0])]
        return q_res, q, kv

    @override
    def _project_batch(self, x, params, rsg, a_pos = None):
        res = super()._project_batch(x, params, rsg, a_pos = a_pos)
        if self.o_gate is not None:
            q_res = res[0]  # (1, B * S, q_lora)
            gate = torch.sigmoid(self.o_gate.forward(q_res, params, out_dtype = torch.half))
            params[f"ernie_o_gate:{self.key}"] = [gate]
        return res

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        if self.num_q_heads == 0 and self.vha_tp_rank > 0:
            # Join the low-rank VHA all-reduce with zeros before the trailing output reduction
            mode = params.get("attn_mode", "flash_attn_nc")
            if mode != "flash_attn" and x.shape[0] > 1:
                z = torch.zeros(
                    (1, x.shape[1], self.vha_tp_rank, self.head_dim),
                    dtype = torch.float, device = x.device,
                )
                for _ in range(x.shape[0]):
                    params["backend"].all_reduce(z, False)
            else:
                z = torch.zeros(
                    (x.shape[0], x.shape[1], self.vha_tp_rank, self.head_dim),
                    dtype = torch.float, device = x.device,
                )
                params["backend"].all_reduce(z, False)
        return super().forward(x, params, out_dtype)

    @override
    def _project_o_grouped(self, o, params, out_dtype, mgemm_out = False):
        G, bsz, seq, width = o.shape
        if self.vha_mix is not None or (self.vha_tp_rank > 0 and self.vha_u is not None):
            hpg = self.num_q_heads // self.o_groups
            hd = self.head_dim
            if self.vha_mix is not None:
                if bsz == 1 and seq == 1 and o.dtype == torch.half and self.vha_mix_h is not None:
                    # (G, 1, 1, hpg*hd) is already contiguous (num_q_heads, hd)
                    o = torch.matmul(self.vha_mix_h, o.view(self.num_q_heads, hd)).view(G, 1, 1, width)
                else:
                    oh = o.permute(1, 2, 0, 3).reshape(bsz, seq, self.num_q_heads, hd)
                    m = self.vha_mix_h if (o.dtype == torch.half and self.vha_mix_h is not None) else self.vha_mix.to(oh.dtype)
                    oh = torch.einsum("hg,...gd->...hd", m, oh)
                    o = oh.reshape(bsz, seq, G, hpg * hd).permute(2, 0, 1, 3).contiguous()
            else:
                # Sharded TP VHA: o_local + V_local @ all_reduce(U_local^T @ o_local) in fp32
                oh = o.permute(1, 2, 0, 3).reshape(bsz, seq, self.num_q_heads, hd)
                z = torch.einsum("hr,bshd->bsrd", self.vha_u.float(), oh.float()).contiguous()
                params["backend"].all_reduce(z)
                oh = (oh.float() + torch.einsum("hr,bsrd->bshd", self.vha_v.float(), z)).to(oh.dtype)
                o = oh.reshape(bsz, seq, G, hpg * hd).permute(2, 0, 1, 3).contiguous()

        if not self.woa_multi_ready and self.device is not None:
            self._build_woa_multi()
        use_mg = (
            self.wo_a_multi is not None and bsz == 1 and seq <= 32
            and not any(k in params for k in ("capture", "quant_preserve", "ovr", "reconstruct"))
        )
        if use_mg:
            mu = self.wo_a_multi
            A = o[:, 0]
            ah = g_tensor_cache.get(o.device, tuple(A.shape), torch.half, "dsv4_woa_had")
            C = g_tensor_cache.get(o.device, (G, seq, mu.out_features), torch.half,
                                   "dsv4_woa_c") if mgemm_out else \
                torch.empty((G, seq, mu.out_features), dtype = torch.half, device = o.device)
            ext.exl3_mgemm(
                A, mu.ptrs_trellis, C, mu.ptrs_suh, ah, mu.ptrs_svh,
                self.woa_indices, None, mu.K, -1, mu.mcg, mu.mul1,
                -1, -1, 0, 1, None, None
            )
            if seq == 1:
                o2 = C.view(1, 1, G * mu.out_features)
            elif mgemm_out:
                o2 = g_tensor_cache.get(o.device, (seq, G * mu.out_features), torch.half, "dsv4_woa_t")
                o2.view(seq, G, mu.out_features).copy_(C.transpose(0, 1))
                o2 = o2.unsqueeze(0)
            else:
                o2 = C.permute(1, 0, 2).reshape(seq, G * mu.out_features).unsqueeze(0)
        else:
            o2 = torch.cat([self.wo_a[g].forward(o[g], params) for g in range(self.o_groups)], dim = -1)

        gate_q = params.get(f"ernie_o_gate:{self.key}")
        if gate_q:
            gate = gate_q.pop(0)
            if not gate_q:
                params.pop(f"ernie_o_gate:{self.key}", None)
            if gate.dtype == o2.dtype:
                o2 = o2 * gate
            else:
                o2 = o2 * gate.to(o2.dtype)
        if use_mg and mgemm_out and self.wob_multi is not None and seq <= 32:
            return self._mgemm1(self.wob_multi, o2.contiguous(),
                                out_dtype or self.out_dtype,
                                f"dsv4_wob1_L{self.layer_idx}")
        return self.wo_b.forward(o2, params, out_dtype = out_dtype or self.out_dtype)

    def make_tp_allocation(self, options: dict):
        tpas = super().make_tp_allocation(options)
        tpa = tpas[0]
        if self.o_gate is not None:
            tpa.storage_to_split += self.o_gate.storage_size()
            tpa.recons_temp = max(tpa.recons_temp, self.o_gate.recons_size())
        # Place each ERNIE HCA layer whole on one rank (round-robin across GPUs, like DSA):
        # eliminates the mid-attention VHA all_reduce, avoids duplicating KV/compressor state,
        # turns output reduction into a single broadcast, and keeps BC_DSV4Attention CUDA graphs
        # active under TP.
        tpa.storage_to_split += tpa.storage_per_device
        tpa.storage_per_device = 0
        tpa.channel_width = self.o_groups
        tpa.channels_to_split = 1
        tpa.max_devices = 1
        return tpas

    def tp_export(self, plan, producer):
        e = super().tp_export(plan, producer)
        e["cls"] = Ernie5_5HCAAttention
        e["attn_key"] = self.attn_key
        e["o_gate"] = self.o_gate.tp_export(plan, producer) if self.o_gate is not None else None
        e["vha_u"] = producer.send(self.vha_u) if self.vha_u is not None else None
        e["vha_v"] = producer.send(self.vha_v) if self.vha_v is not None else None
        e["vha_mix"] = producer.send(self.vha_mix) if self.vha_mix is not None else None
        e["vha_rank"] = self.vha_u.shape[1] if self.vha_u is not None else 0
        return e

    @staticmethod
    def tp_import(local_context, exported, plan, **kwargs):
        module = DSV4Attention.tp_import(local_context, exported, plan, **kwargs)
        module.__class__ = Ernie5_5HCAAttention
        module.attn_key = exported["attn_key"]
        module.vha_u = None
        module.vha_v = None
        module.vha_mix = None
        module.vha_mix_h = None
        module.vha_tp_rank = 0

        kw = exported["kwargs"]
        key = kw["key"]
        o_lora_rank = kw["o_lora_rank"]
        full_heads = exported["num_q_heads"]
        full_groups = exported["o_groups"]
        hpg = full_heads // full_groups
        first, last, _ = plan[key]
        num_groups = last - first

        if num_groups and exported.get("o_gate") is not None:
            o_gate_split = (True, first * o_lora_rank, last * o_lora_rank)
            og = exported["o_gate"]
            module.o_gate = og["cls"].tp_import_split(local_context, og, plan, o_gate_split)
        else:
            module.o_gate = None

        consumer = local_context["consumer"]
        if exported.get("vha_u") is not None and exported.get("vha_v") is not None:
            # Use tp_owner (not local num_groups == full_groups) so every rank agrees on
            # whether VHA runs locally on the single owner or via low-rank all-reduce
            if module.tp_owner is not None:
                if num_groups:
                    module.vha_mix = consumer.recv(exported["vha_mix"], cuda = True)
                    module.vha_mix_h = module.vha_mix.half().contiguous()
            else:
                module.vha_tp_rank = exported["vha_rank"]
                if num_groups:
                    module.vha_u = consumer.recv(
                        exported["vha_u"], cuda = True, slice_dim = 0,
                        first = first * hpg, last = last * hpg,
                    )
                    module.vha_v = consumer.recv(
                        exported["vha_v"], cuda = True, slice_dim = 0,
                        first = first * hpg, last = last * hpg,
                    )
        return module


class ErnieNormedLinear(Module):
    """latent_norm followed by fc2_latent_proj: ERNIE normalizes the routed latent sum
    BEFORE the up-projection (exl3's routed_post_norm slot runs after it, so the MoE gets
    this wrapper as its latent_out instead)."""

    nonlinear = True

    def __init__(self, config: Config | None, norm: RMSNorm, linear: Linear):
        super().__init__(config = config, key = linear.key, qmap = None)
        self.norm = norm
        self.linear = linear
        self.register_submodule(norm)
        self.register_submodule(linear)

    @override
    def optimizer_targets(self):
        return self.linear.optimizer_targets()

    def storage_size(self):
        return self.linear.storage_size()

    def tp_export(self, plan, producer):
        return {
            "cls": ErnieNormedLinear,
            "norm": self.norm.tp_export(plan, producer),
            "linear": self.linear.tp_export(plan, producer),
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        norm = exported["norm"]["cls"].tp_import(local_context, exported["norm"], plan)
        linear = exported["linear"]["cls"].tp_import(local_context, exported["linear"], plan)
        module = ErnieNormedLinear(None, norm, linear)
        module.device = local_context["device"]
        return module

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        return self.linear.forward(self.norm.forward(x, params), params, out_dtype = out_dtype)


class Ernie5_5MoE(BlockSparseMLP):
    """Latent MoE with the split-feature dual router: gate.weight and gate.weight_1 are
    separate (E, H) tensors, fused here into the (2E, H) cfg.gate_tensor the ernie router
    consumes."""

    def __init__(self, **kwargs):
        kwargs.setdefault("router_type", "ernie")
        super().__init__(**kwargs)
        self._gate_dtype = torch.bfloat16

    def _build_routing_cfg(self, gate_tensor: torch.Tensor):
        device = self.device
        self.routing_cfg = RoutingCFG(
            gate_tensor = gate_tensor,
            router_bias = None,
            gate_tensor_t = None,
            num_experts = self.num_experts,
            num_experts_per_tok = self.num_experts_per_tok,
            router_logits_bsz1 = torch.empty((1, self.num_experts), dtype = torch.half, device = device),
            routing_weights_bsz1 = torch.empty((1, self.num_experts_per_tok), dtype = torch.half, device = device),
            selected_experts_bsz1 = torch.empty((1, self.num_experts_per_tok), dtype = torch.long, device = device),
            e_score_correction_bias = self.e_score_correction_bias,
            e_score_bias_h = None,
            tid2eid = self.tid2eid,
            e_score_bias_vl = self.e_score_bias_vl,
            routed_scaling_factor = self.routed_scaling_factor,
            n_group = self.n_group,
            topk_group = self.topk_group,
            per_expert_scale = self.per_expert_scale,
            logits_dtype = torch.half,
        )

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        if self.routing_cfg is None:
            self.load_routing(**kwargs)

    @override
    def load_routing(self, **kwargs):
        device = self.device
        stc = self.config.stc
        w0_raw = stc.get_tensor(f"{self.key}.gate.weight", device, no_defer = True, allow_bf16 = True, arena = False)
        w1_raw = stc.get_tensor(f"{self.key}.gate.weight_1", device, no_defer = True, allow_bf16 = True, arena = False)
        self._gate_dtype = w0_raw.dtype
        w0 = w0_raw.float()
        w1 = w1_raw.float()
        assert w0.shape == w1.shape and w0.shape[0] == self.num_experts
        if self.cpu_split_first is not None and getattr(self, "_split_perm", None) is not None:
            perm_t = torch.tensor(self._split_perm, device = device)
            w0 = w0[perm_t]
            w1 = w1[perm_t]
        gate_tensor = torch.cat((w0, w1), dim = 0).contiguous()   # (2E, H)
        self._build_routing_cfg(gate_tensor)

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.routing_cfg is not None and self.routing_cfg.gate_tensor is not None:
            E = self.num_experts
            g = self.routing_cfg.gate_tensor.to(self._gate_dtype)
            t[f"{self.key}.gate.weight"] = g[:E].contiguous()
            t[f"{self.key}.gate.weight_1"] = g[E:].contiguous()
        return t

    def make_tp_allocation(self, options: dict):
        tpas = super().make_tp_allocation(options)
        # Replicated dual router (2E, H) fp32
        tpas[0].storage_per_device += 2 * self.num_experts * self.hidden_size * 4
        return tpas

    def tp_export(self, plan, producer):
        e = super().tp_export(plan, producer)
        e["cls"] = Ernie5_5MoE
        e["gate_tensor"] = (
            producer.send(self.routing_cfg.gate_tensor)
            if self.routing_cfg is not None and self.routing_cfg.gate_tensor is not None
            else None
        )
        return e

    @staticmethod
    def tp_import(local_context, exported, plan, **kwargs):
        consumer = local_context["consumer"]
        module = BlockSparseMLP.tp_import(local_context, exported, plan, **kwargs)
        module.__class__ = Ernie5_5MoE
        module._gate_dtype = torch.bfloat16
        if exported.get("gate_tensor") is not None:
            gate_tensor = consumer.recv(exported["gate_tensor"], cuda = True)
            module._build_routing_cfg(gate_tensor)
        return module


class Ernie5_5Head(Linear):
    """lm_head with the learned multimax: logits += t0*relu(r0-x) + t1*relu(x-r1)
    + t2*relu(r2-x)^2 + t3*relu(x-r3)^2, computed in fp32."""

    _mm_keys = ("model.lm_head.multimax_ranges", "model.lm_head.multimax_ts")

    def __init__(self, config: Config | None, **kwargs):
        super().__init__(config, **kwargs)
        self.mm_ranges = None
        self.mm_ts = None

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        r = stc.get_tensor(self._mm_keys[0], device, no_defer = True,
                           allow_bf16 = True, arena = False, optional = True)
        t = stc.get_tensor(self._mm_keys[1], device, no_defer = True,
                           allow_bf16 = True, arena = False, optional = True)
        if r is not None and t is not None:
            self.mm_ranges = r.float().contiguous()
            self.mm_ts = t.float().contiguous()

    @override
    def unload(self):
        super().unload()
        self.mm_ranges = None
        self.mm_ts = None

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.mm_ranges is not None and self.mm_ts is not None:
            t[self._mm_keys[0]] = self.mm_ranges.contiguous()
            t[self._mm_keys[1]] = self.mm_ts.contiguous()
        return t

    @override
    def get_compile_sizes(self, stc):
        sizes = super().get_compile_sizes(stc)
        for k in self._mm_keys:
            if stc.has_tensor(k):
                sizes.append(stc.get_tensor_size(k))
        return sizes

    @override
    def get_compile_tensors(self, stc):
        t = super().get_compile_tensors(stc)
        for k in self._mm_keys:
            if stc.has_tensor(k):
                t[k] = stc.get_tensor(k, allow_bf16 = True)
        return t

    def tp_export(self, plan, producer):
        e = super().tp_export(plan, producer)
        e["cls"] = Ernie5_5Head
        e["mm_ranges"] = producer.send(self.mm_ranges) if self.mm_ranges is not None else None
        e["mm_ts"] = producer.send(self.mm_ts) if self.mm_ts is not None else None
        return e

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        key = exported["kwargs"]["key"]
        first, last, unit = plan[key] if key in plan else (None, None, "channels")
        assert unit == "channels"
        split = (True, first, last) if first is not None else None
        device = local_context["device"]
        module = Ernie5_5Head(config = None, **exported["kwargs"])
        module.device = device
        module.inner = exported["inner"]["cls"].tp_import_split(local_context, exported["inner"], plan, split)
        module.quant_type = module.inner.quant_type
        if split is not None:
            split_out, f0, _ = split
            module._adopt_inner_dims(exported, out_first = f0 if split_out else None,
                                     in_first = f0 if not split_out else None)
        else:
            module._adopt_inner_dims(exported)
        if exported.get("mm_ranges") is not None and exported.get("mm_ts") is not None:
            module.mm_ranges = consumer.recv(exported["mm_ranges"], cuda = True)
            module.mm_ts = consumer.recv(exported["mm_ts"], cuda = True)
        return module

    def forward_raw(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        return super().forward(x, params, out_dtype)

    def apply_multimax(self, lf: torch.Tensor) -> torch.Tensor:
        if self.mm_ranges is None:
            return lf
        r = self.mm_ranges if self.mm_ranges.device == lf.device else to_device(self.mm_ranges, lf.device)
        t = self.mm_ts if self.mm_ts.device == lf.device else to_device(self.mm_ts, lf.device)
        return (
            lf
            + t[0] * (r[0] - lf).relu()
            + t[1] * (lf - r[1]).relu()
            + t[2] * (r[2] - lf).relu().square()
            + t[3] * (lf - r[3]).relu().square()
        )

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        logits = self.forward_raw(x, params, out_dtype)
        if self.mm_ranges is None:
            return logits
        return self.apply_multimax(logits.float()).to(logits.dtype)


class Ernie5_5Model(Model):
    config_class = Ernie5_5Config

    def __init__(
        self,
        config: Ernie5_5Config,
        **kwargs
    ):
        super().__init__(config, **kwargs)

        self.modules += [
            Embedding(
                config = config,
                key = "model.embed_tokens",
                vocab_size = config.vocab_size,
                hidden_size = config.hidden_size,
            ),
            ExpandStreams(
                config = config,
                key = "hc_expand",
                hc_mult = config.hc_mult,
            )
        ]

        self.first_block_idx = len(self.modules)

        for idx in range(config.num_hidden_layers):
            key = f"model.layers.{idx}"
            attn = self.make_attn(idx, key)
            mlp = self.make_mlp(idx, key)
            self.modules += [
                TransformerBlock(
                    config = config,
                    key = key,
                    layer_idx = idx,
                    attn_norm = RMSNorm(config, f"{key}.input_layernorm", config.rms_norm_eps),
                    attn = attn,
                    attn_hc = self.make_hc(key, "self_attention"),
                    mlp_norm = RMSNorm(config, f"{key}.post_attention_layernorm", config.rms_norm_eps),
                    mlp = mlp,
                    mlp_hc = self.make_hc(key, "mlp"),
                )
            ]

        self.last_kv_module_idx = len(self.modules) - 1

        head_alt_key = None
        if config.tie_word_embeddings and not self.config.stc.has_tensor("lm_head"):
            head_alt_key = "model.embed_tokens"

        self.modules += [
            ErnieHeadContract(
                config = config,
                key = "model.mhc_contract.hc_head",
                hc_mult = config.hc_mult,
                rms_norm_eps = config.rms_norm_eps,
                hc_eps = config.hc_eps,
            ),
            RMSNorm(
                config = config,
                key = "model.norm",
                rms_norm_eps = config.rms_norm_eps,
                out_dtype = torch.half,
            ),
            Ernie5_5Head(
                config = config,
                key = "lm_head",
                qbits_key = "head_bits",
                alt_key = head_alt_key,
                in_features = config.hidden_size,
                out_features = config.vocab_size,
                qmap = "block",
                caps = {"logits_output": True},
            )
        ]

        self.logit_layer_idx = len(self.modules) - 1
        self.calibration_all_experts = True

        # Hybrid cache: HCA layers use recurrent rings + paged pools (DSV4State / CacheLayer_dsa),
        # DSA layers use paged MLA cache (CacheLayer_MLA_*)
        self.caps.update({
            "recurrent_states": True,
            "default_recurrent_checkpoint_interval": 2048,
        })
        from ..cache.dsa import DSV4State
        self.recurrent_state_cls = DSV4State

    hc_carry_pre = False

    def make_hc(self, key: str, tag: str) -> ErnieHyperConnection:
        config = self.config
        return ErnieHyperConnection(
            config = config,
            key = f"{key}.{tag}_hyper_connection",
            hc_mult = config.hc_mult,
            hidden_size = config.hidden_size,
            sinkhorn_iters = config.hc_sinkhorn_iters,
            hc_eps = config.hc_eps,
            rms_norm_eps = config.rms_norm_eps,
            carry_pre = self.hc_carry_pre,
        )

    def make_attn(self, idx: int, key: str):
        config = self.config
        ltype = config.layer_types[idx]
        o_gate = self._make_o_gate(key, idx)
        if ltype == "hca":
            return self.make_attn_hca(idx, key, o_gate)
        return self.make_attn_dsa(idx, key, o_gate)

    def _make_o_gate(self, key: str, idx: int) -> Linear | None:
        config = self.config
        stc = self.config.stc
        if not any(stc.has_tensor(f"{key}.self_attn.gate_proj.{t}") for t in ("weight", "trellis")):
            return None
        if config.layer_types[idx] == "hca":
            in_features = config.q_lora_rank
            out_features = config.o_groups * config.o_lora_rank
            qmap = "block.attn.q_b"
        else:
            in_features = config.mla_q_lora_rank
            out_features = config.mla_num_heads * config.mla_v_head_dim
            qmap = "block.attn.q_a"
        return Linear(
            config = config,
            key = f"{key}.self_attn.gate_proj",
            in_features = in_features,
            out_features = out_features,
            qmap = qmap,
            out_dtype = torch.half,
            trim_padded_out = True,
            select_hq_bits = 2,
        )

    def make_attn_hca(self, idx: int, key: str, o_gate) -> Ernie5_5HCAAttention:
        config = self.config
        k = f"{key}.self_attn"
        core = f"{k}.core_attention"
        group_width = config.num_q_heads * config.head_dim // config.o_groups
        return Ernie5_5HCAAttention(
            config = config,
            key = core,
            layer_idx = idx,
            attn_key = k,
            layer_type = "hca",
            hidden_size = config.hidden_size,
            num_q_heads = config.num_q_heads,
            head_dim = config.head_dim,
            rope_head_dim = config.qk_rope_head_dim,
            q_lora_rank = config.q_lora_rank,
            o_groups = config.o_groups,
            o_lora_rank = config.o_lora_rank,
            sliding_window = config.sliding_window,
            compress_rate = 128,
            rope_theta = config.rope_theta,
            compress_rope_theta = config.compress_rope_theta,
            rope_scaling = config.rope_scaling,
            rms_norm_eps = config.rms_norm_eps,
            qmap = "block.attn",
            out_dtype = torch.float,
            select_hq_bits = 2,
            q_a = Linear(
                config, f"{k}.linear_q_down_proj", config.hidden_size, config.q_lora_rank,
                qmap = "block.attn", out_dtype = torch.half, trim_padded_out = True,
                select_hq_bits = 2,
            ),
            q_norm = RMSNorm(config, f"{k}.q_layernorm", config.rms_norm_eps),
            q_b = Linear(
                config, f"{k}.linear_q_up_proj", config.q_lora_rank,
                config.num_q_heads * config.head_dim,
                qmap = "block.attn.q_b", out_dtype = torch.half, trim_padded_out = True,
                select_hq_bits = 2,
            ),
            wkv = Linear(
                config, f"{k}.linear_kv_proj", config.hidden_size, config.head_dim,
                qmap = "block.attn", out_dtype = torch.half, trim_padded_out = True,
                select_hq_bits = 2,
            ),
            kv_norm = RMSNorm(config, f"{k}.kv_layernorm", config.rms_norm_eps),
            wo_a = [
                Linear(
                    config,
                    f"{k}.linear_o_group_proj.slice.{g}",
                    group_width,
                    config.o_lora_rank,
                    fkey = f"{k}.linear_o_group_proj",
                    frange = [g * config.o_lora_rank, (g + 1) * config.o_lora_rank],
                    frange_dim = 0,
                    fdequant = _wo_a_dequant,
                    qmap = f"block.attn.o.{g}",
                    out_dtype = torch.half,
                    trim_padded_out = True,
                    select_hq_bits = 2,
                )
                for g in range(config.o_groups)
            ],
            wo_b = Linear(
                config, f"{k}.o_proj", config.o_groups * config.o_lora_rank,
                config.hidden_size,
                qmap = "block.attn.o_b", out_dtype = torch.float, trim_padded_out = True,
                select_hq_bits = 2,
            ),
            o_gate = o_gate,
        )

    def make_attn_dsa(self, idx: int, key: str, o_gate) -> Ernie5_5DSAAttention:
        config = self.config
        return Ernie5_5DSAAttention(
            config = config,
            key = f"{key}.self_attn",
            layer_idx = idx,
            hidden_size = config.hidden_size,
            num_q_heads = config.mla_num_heads,
            kv_lora_rank = config.mla_kv_lora_rank,
            qk_nope_head_dim = config.mla_qk_nope_head_dim,
            qk_rope_head_dim = config.mla_qk_rope_head_dim,
            v_head_dim = config.mla_v_head_dim,
            rope_settings = RopeSettings(
                head_dim = config.mla_qk_rope_head_dim,
                rope_theta = config.rope_theta,
                rope_style = RopeStyle.GPTJ,
            ),
            q_lora_rank = config.mla_q_lora_rank,
            rms_norm_eps = config.rms_norm_eps,
            qmap = "block.attn",
            out_dtype = torch.float,
            select_hq_bits = 2,
            indexer_mode = "full",
            index_n_heads = config.index_n_heads,
            index_head_dim = config.index_head_dim,
            index_topk = config.index_topk,
            index_norm_eps = config.rms_norm_eps,
            key_indexer = "core_attention.indexer",
            index_window = config.sliding_window,
            indexer_rope_settings = RopeSettings(
                head_dim = config.mla_qk_rope_head_dim,
                rope_theta = config.rope_theta,
                rope_style = RopeStyle.NEOX,
            ),
            o_gate = o_gate,
        )

    def make_mlp(self, idx: int, key: str) -> BlockSparseMLP | GatedMLP:
        config = self.config
        if idx < config.first_k_dense_replace:
            return GatedMLP(
                config = config,
                key = f"{key}.mlp",
                hidden_size = config.hidden_size,
                intermediate_size = config.intermediate_size,
                key_up = "up_proj",
                key_gate = "gate_proj",
                key_down = "down_proj",
                qmap = "block.mlp",
                out_dtype = torch.float,
                activation_fn = "swiglu_softcap",
                act_limit = config.activation_situ_beta,
                act_limit2 = config.activation_situ_linear_beta,
            )
        latent_norm = RMSNorm(
            config, f"{key}.block_sparse_moe.latent_norm", config.rms_norm_eps)
        fc2 = Linear(
            config = config,
            key = f"{key}.block_sparse_moe.fc2_latent_proj",
            in_features = config.moe_latent_size,
            out_features = config.hidden_size,
            qmap = "block.mlp.latent_out",
            out_dtype = torch.float,
            select_hq_bits = 2,
        )
        return Ernie5_5MoE(
            config = config,
            key = f"{key}.block_sparse_moe",
            hidden_size = config.hidden_size,
            intermediate_size = config.moe_intermediate_size,
            num_experts = config.num_experts,
            num_experts_per_tok = config.num_experts_per_tok,
            latent_size = config.moe_latent_size,
            key_latent_in = "fc1_latent_proj",
            latent_out = ErnieNormedLinear(config, latent_norm, fc2),
            latent_hq_bits = 2,
            key_up = "experts.{expert_idx}.w3",
            key_gate = "experts.{expert_idx}.w1",
            key_down = "experts.{expert_idx}.w2",
            key_e_score_bias = "e_score_correction_bias",
            key_per_expert_scale = "gate.routed_scaling_factor_param",
            qmap = "block.mlp",
            interm_dtype = torch.half,
            out_dtype = torch.float,
            activation_fn = "swiglu_softcap",
            act_limit = config.activation_situ_beta,
            act_limit2 = config.activation_situ_linear_beta,
            router_type = "ernie",
            routed_scaling_factor = config.routed_scaling_factor,
            shared_experts = GatedMLP(
                config = config,
                key = f"{key}.block_sparse_moe.shared_experts",
                hidden_size = config.hidden_size,
                intermediate_size = config.moe_intermediate_size * config.num_shared_experts,
                key_up = "w3",
                key_gate = "w1",
                key_down = "w2",
                qmap = "block.mlp",
                out_dtype = torch.float,
                activation_fn = "swiglu_softcap",
                act_limit = config.activation_situ_beta,
                act_limit2 = config.activation_situ_linear_beta,
            ),
        )

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        params["input_ids"] = input_ids
        return prepare_for_attn(input_ids, params)