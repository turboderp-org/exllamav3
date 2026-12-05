from __future__ import annotations
from typing_extensions import override
import os
import weakref
import torch
from torch import nn
import torch.nn.functional as F

from ..cache import Cache
from ..model.model import Model
from ..modules import RMSNorm, Linear, Embedding, GatedMLP, TransformerBlock
from ..modules.dsv4 import DSV4Attention
from ..modules.arch_specific.dspark import DSparkAttention, DSparkInputLayer, dspark_fp8_kv, fp8_fake_quant_, to_dev
from ..modules.attention_fn.dsa_triton import dsa_attn
from ..modules.attn import prepare_for_attn
from ..util.device_copy import to_device
from ..util.tensor import get_for_device
from .ernie5_5 import (
    Ernie5_5Config,
    Ernie5_5HCAAttention,
    Ernie5_5Head,
    Ernie5_5MoE,
    ErnieHeadContract,
    ErnieHyperConnection,
    ErnieNormedLinear,
    _wo_a_dequant,
)

# ERNIE 5.5 Flash Preview MTP component = the bundled 3-layer DSpark block drafter under
# model.mtp.*: 3 sliding-window HCA-family blocks (VHA postmix, sigmoid o_gate, latent MoE
# with split-feature dual router and SiTU activation, mHC residual streams), entered via
# model.mtp.feature_projection / feature_norm over concatenated stream-mean trunk taps at
# dspark_target_layer_ids, and exited via model.mtp.mhc_contract / norm into the shared
# trunk lm_head (raw logits + Markov bigram bias, then multimax).


class ErnieMarkovEmbedding(Embedding):
    """Markov bigram w1 embedding. The source checkpoint stores it transposed as
    (markov_rank, vocab_size); transpose on load to standard (vocab_size, markov_rank)
    while also accepting an already-transposed EXL3 checkpoint."""

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        stc = self.config.stc
        weight = stc.get_tensor(
            self.key + ".weight", self.device,
            no_defer = True, float2half = True, allow_bf16 = True, arena = False,
        )
        if weight.shape == (self.hidden_size, self.vocab_size):
            weight = weight.t().contiguous()
        self._numel = weight.numel()
        self.embedding = nn.Embedding(*weight.shape, _weight = weight, _freeze = True)


class Ernie5_5DSparkAttention(Ernie5_5HCAAttention):
    """Compressor-less ERNIE 5.5 HCA attention with DSpark block-parallel non-causal draft
    semantics: VHA postmix + sigmoid o_gate + grouped wo_a/wo_b on top of DSparkAttention's
    sliding-window ring state and main-kv tap projection."""

    @override
    def _allow_bc_dsa(self) -> bool:
        return False

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        bsz, s, _ = x.shape
        device = x.device
        rsg = params["recurrent_states"]
        rsl = self._get_rsl(rsg[0], (self.layer_idx, params.get("layer_instance", 0)))
        seqlens = params["cache_seqlens"]
        H, D, rd = self.num_q_heads, self.head_dim, self.rope_head_dim
        positions = get_for_device(params, "cache_seqlens", device)

        # Call base DSV4Attention._project_qkv so we queue one batch-wide o_gate tensor
        ql, q, kv = DSV4Attention._project_qkv(self, x, params, 0, positions)
        if dspark_fp8_kv:
            fp8_fake_quant_(kv[..., : D - rd])

        hpg = H // self.o_groups
        pc0 = x.new_empty((1, D - rd), dtype = torch.half)
        pr0 = x.new_empty((1, rd), dtype = torch.half)
        bt0 = torch.zeros((1, 1), dtype = torch.int32, device = device)
        outs = []

        for r in range(bsz):
            rs = rsg[r]
            p0 = int(seqlens[r])
            assert rs.position == p0, f"{self.key}: draft state at {rs.position}, K/V position {p0}"
            hist = min(self.sliding_window, p0)
            assert p0 - rs.window_beg >= hist, f"{self.key}: window rows not resident"
            outs.append(dsa_attn(
                q[r].half().contiguous(),
                pc0, pr0, bt0,
                sinks = self.sinks,
                ring = rsl.ring[rs.slot],
                kv_chunk = kv[r].contiguous(),
                win_len = hist + s,
                win_floor = p0 - hist,
                ring_beg = rs.window_beg,
                pool_len = 0,
                q_pos0 = p0,
                compress_rate = 1,
                scale = self.sm_scale,
                derot_inv_freq = self._rope_type_neg(),
                groups = self.o_groups,
                nc_block = True,
                out = torch.empty((self.o_groups, s, hpg * D), dtype = torch.half, device = device),
            ))

        # (G, bsz, s, hpg * D) -> _project_o_grouped applies VHA postmix, grouped wo_a, o_gate, wo_b
        o = torch.stack(outs, dim = 1).contiguous()
        if self.o_gate is not None:
            gate = torch.sigmoid(self.o_gate.forward(ql, params, out_dtype = torch.half))
            params[f"ernie_o_gate:{self.key}"] = [gate]
        return self._project_o_grouped(o, params, out_dtype)

    project_rows = DSparkAttention.project_rows
    plan_state_rows = DSparkAttention.plan_state_rows
    write_state_rows = DSparkAttention.write_state_rows
    commit_state_rows = DSparkAttention.commit_state_rows


class Ernie5_5MTPModel(Model):

    def __init__(
        self,
        config: Ernie5_5Config,
        **kwargs
    ):
        super().__init__(config, **kwargs)

        h = config.hidden_size
        n_taps = max(len(config.dspark_target_layer_ids), 1)

        self.input_layer = DSparkInputLayer(
            config = config,
            key = "model.mtp.input",
            hidden_size = h,
            n_taps = n_taps,
            hc_mult = config.hc_mult,
            noise_token_id = config.dspark_noise_token_id,
            block_size = config.dspark_block_size,
            rms_norm_eps = config.rms_norm_eps,
            key_main_proj = "model.mtp.feature_projection",
            key_main_norm = "model.mtp.feature_norm",
        )
        self.modules = [self.input_layer]

        self.first_block_idx = len(self.modules)
        self.attn_modules = []

        group_width = config.num_q_heads * config.head_dim // config.o_groups
        stc = config.stc

        for idx in range(config.num_mtp_layers):
            key = f"model.mtp.{idx}"
            k = f"{key}.self_attn"
            core = f"{k}.core_attention"

            o_gate = None
            if any(stc.has_tensor(f"{k}.gate_proj.{t}") for t in ("weight", "trellis")):
                o_gate = Linear(
                    config = config,
                    key = f"{k}.gate_proj",
                    in_features = config.q_lora_rank,
                    out_features = config.o_groups * config.o_lora_rank,
                    qmap = "block.attn.q_b",
                    qbits_key = "mtp_bits",
                    out_dtype = torch.half,
                    trim_padded_out = True,
                    select_hq_bits = 2,
                )

            attn = Ernie5_5DSparkAttention(
                config = config,
                key = core,
                layer_idx = idx,
                attn_key = k,
                layer_type = "sliding",
                hidden_size = h,
                num_q_heads = config.num_q_heads,
                head_dim = config.head_dim,
                rope_head_dim = config.qk_rope_head_dim,
                q_lora_rank = config.q_lora_rank,
                o_groups = config.o_groups,
                o_lora_rank = config.o_lora_rank,
                sliding_window = config.sliding_window,
                compress_rate = None,
                rope_theta = config.rope_theta,
                compress_rope_theta = config.compress_rope_theta,
                rope_scaling = config.rope_scaling,
                rms_norm_eps = config.rms_norm_eps,
                qmap = "block.attn",
                out_dtype = torch.float,
                qbits_key = "mtp_bits",
                select_hq_bits = 2,
                q_a = Linear(
                    config, f"{k}.linear_q_down_proj", h, config.q_lora_rank,
                    qmap = "block.attn", qbits_key = "mtp_bits", out_dtype = torch.half,
                    trim_padded_out = True, select_hq_bits = 2,
                ),
                q_norm = RMSNorm(config, f"{k}.q_layernorm", config.rms_norm_eps),
                q_b = Linear(
                    config, f"{k}.linear_q_up_proj", config.q_lora_rank,
                    config.num_q_heads * config.head_dim,
                    qmap = "block.attn.q_b", qbits_key = "mtp_bits", out_dtype = torch.half,
                    trim_padded_out = True, select_hq_bits = 2,
                ),
                wkv = Linear(
                    config, f"{k}.linear_kv_proj", h, config.head_dim,
                    qmap = "block.attn", qbits_key = "mtp_bits", out_dtype = torch.half,
                    trim_padded_out = True, select_hq_bits = 2,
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
                        qbits_key = "mtp_bits",
                        out_dtype = torch.half,
                        trim_padded_out = True,
                        select_hq_bits = 2,
                    )
                    for g in range(config.o_groups)
                ],
                wo_b = Linear(
                    config, f"{k}.o_proj", config.o_groups * config.o_lora_rank, h,
                    qmap = "block.attn.o_b", qbits_key = "mtp_bits", out_dtype = torch.float,
                    trim_padded_out = True, select_hq_bits = 2,
                ),
                o_gate = o_gate,
            )
            self.attn_modules.append(attn)

            latent_norm = RMSNorm(
                config, f"{key}.block_sparse_moe.latent_norm", config.rms_norm_eps
            )
            fc2 = Linear(
                config = config,
                key = f"{key}.block_sparse_moe.fc2_latent_proj",
                in_features = config.moe_latent_size,
                out_features = h,
                qmap = "block.mlp.latent_out",
                qbits_key = "mtp_bits",
                out_dtype = torch.float,
                select_hq_bits = 2,
            )
            mlp = Ernie5_5MoE(
                config = config,
                key = f"{key}.block_sparse_moe",
                hidden_size = h,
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
                qbits_key = "mtp_bits",
                shared_experts = GatedMLP(
                    config = config,
                    key = f"{key}.block_sparse_moe.shared_experts",
                    hidden_size = h,
                    intermediate_size = config.moe_intermediate_size * config.num_shared_experts,
                    key_up = "w3",
                    key_gate = "w1",
                    key_down = "w2",
                    qmap = "block.mlp",
                    out_dtype = torch.float,
                    activation_fn = "swiglu_softcap",
                    act_limit = config.activation_situ_beta,
                    act_limit2 = config.activation_situ_linear_beta,
                    qbits_key = "mtp_bits",
                    select_hq_bits = 2,
                ),
            )

            def _hc(tag: str):
                return ErnieHyperConnection(
                    config = config,
                    key = f"{key}.{tag}_hyper_connection",
                    hc_mult = config.hc_mult,
                    hidden_size = h,
                    sinkhorn_iters = config.hc_sinkhorn_iters,
                    hc_eps = config.hc_eps,
                    rms_norm_eps = config.rms_norm_eps,
                )

            self.modules += [
                TransformerBlock(
                    config = config,
                    key = key,
                    layer_idx = idx,
                    attn_norm = RMSNorm(config, f"{key}.input_layernorm", config.rms_norm_eps),
                    attn = attn,
                    attn_hc = _hc("self_attention"),
                    mlp_norm = RMSNorm(config, f"{key}.post_attention_layernorm", config.rms_norm_eps),
                    mlp = mlp,
                    mlp_hc = _hc("mlp"),
                )
            ]

        self.last_kv_module_idx = len(self.modules) - 1

        # Exit: drafter stream collapse + final norm -> shared trunk lm_head at runtime
        self.modules += [
            ErnieHeadContract(
                config = config,
                key = "model.mtp.mhc_contract.hc_head",
                hc_mult = config.hc_mult,
                rms_norm_eps = config.rms_norm_eps,
                hc_eps = config.hc_eps,
            ),
            RMSNorm(
                config = config,
                key = "model.mtp.norm",
                rms_norm_eps = config.rms_norm_eps,
                out_dtype = torch.half,
            ),
        ]
        self.fwd_end_idx = len(self.modules)

        # Markov bigram head and confidence head (unquantized)
        self.markov_w1 = ErnieMarkovEmbedding(
            config = config,
            key = "model.mtp.markov_head.markov_w1",
            vocab_size = config.vocab_size,
            hidden_size = config.dspark_markov_rank,
            allow_table = False,
        )
        self.markov_w1.caps["prefer_cpu"] = False
        self.markov_w2 = Linear(
            config = config,
            key = "model.mtp.markov_head.markov_w2",
            in_features = config.dspark_markov_rank,
            out_features = config.vocab_size,
            qmap = None,
        )
        self.confidence = Linear(
            config = config,
            key = "model.mtp.confidence_head.projection",
            in_features = h + config.dspark_markov_rank,
            out_features = 1,
            qmap = None,
            pad_to = 1,
        )
        self.modules += [self.markov_w1, self.markov_w2, self.confidence]

        self.draft_conf_threshold = float(os.environ.get("EXL3_DSPARK_CONF", "0.5"))
        self._conf_stats = [] if os.environ.get("EXL3_DSPARK_CONF_STATS") else None

        self.logit_layer_idx = None
        self.caps.update({
            "supports_tp": False,
            "autosplit_load_fwd": False,
            "attach_target": True,
            "dflash_draft": True,
            "default_draft_size": config.dspark_block_size,
            "recurrent_states": True,
        })
        from ..cache.dsa import DSV4State
        self.recurrent_state_cls = DSV4State
        self.attached_model = None
        self.own_embed = None
        self.own_head = None

        # Target trunk stream-mean taps at dspark_target_layer_ids (e.g. {40, 41, 42})
        self.draft_verifier_params.update({
            "export_state_layers": set(config.dspark_target_layer_ids),
        })
        self.calibration_all_experts = True

    def attach_to(self, target):
        self.attached_model = weakref.ref(target)
        self.input_layer.attached_model = weakref.ref(target)
        if getattr(target, "loaded_tp", False):
            self._load_own_embed_head()

    def _load_own_embed_head(self):
        if self.own_head is not None:
            return
        cfg = self.config
        embed = Embedding(
            config = cfg,
            key = "model.embed_tokens",
            vocab_size = cfg.vocab_size,
            hidden_size = cfg.hidden_size,
        )
        embed.load(torch.device("cpu"))
        head_alt_key = None
        if cfg.tie_word_embeddings and not cfg.stc.has_tensor("lm_head"):
            head_alt_key = "model.embed_tokens"
        head = Ernie5_5Head(
            config = cfg,
            key = "lm_head",
            qbits_key = "head_bits",
            alt_key = head_alt_key,
            in_features = cfg.hidden_size,
            out_features = cfg.vocab_size,
            caps = {"logits_output": True},
        )
        head.load(self.modules[self.fwd_end_idx - 1].device)
        self.own_embed = embed
        self.own_head = head
        self.input_layer.own_embed = embed

    @override
    @torch.inference_mode
    def forward(self, input_ids: torch.Tensor, params: dict, **kwargs) -> torch.Tensor:
        x = self.prepare_inputs(input_ids, params)
        params["dspark_seed_ids"] = input_ids
        for i, m in enumerate(self.modules[:self.fwd_end_idx]):
            x = m.prepare_for_device(x, params)
            if i == self.fwd_end_idx - 1:
                params["dspark_prenorm"] = x.clone()    # confidence input is PRE-norm
            x = m.forward(x, params)
        return x

    def update_kv_from_target(
        self,
        target_hidden: list,
        cache: Cache,
        params: dict,
        lengths: list[int] = None,
    ):
        rsg = params.get("recurrent_states")
        assert rsg is not None, "DSpark: update_kv_from_target needs the draft-side recurrent states"
        if lengths is not None:
            max_length = max(lengths)
            target_hidden = [t[:, :max_length] for t in target_hidden]
        device = self.input_layer.main_proj.device
        for i in range(len(target_hidden)):
            target_hidden[i] = to_device(target_hidden[i], device)
        th = torch.cat(target_hidden, dim = -1)
        params = dict(params)
        params["dspark_main_x"] = self.input_layer.project_taps(th, {})
        positions = params["cache_seqlens"].tolist()
        plan = self.attn_modules[0].plan_state_rows(rsg, positions, lengths, th.shape[1])
        for attn in self.attn_modules:
            mx = get_for_device(params, "dspark_main_x", attn.device)
            attn.write_state_rows(rsg, plan, attn.project_rows(mx, params))
        Ernie5_5DSparkAttention.commit_state_rows(rsg, plan)

    def sample_from_state(self, state: torch.Tensor, params: dict) -> torch.Tensor:
        if self.own_head is not None:
            lm = self.own_head
        else:
            am = self.attached_model()
            lm = am.modules[am.logit_layer_idx]
        # Raw linear logits before multimax (vLLM-ERNIE applies multimax AFTER Markov bias)
        logits = lm.forward_raw(lm.prepare_for_device(state, params), params).float()
        b, s, _ = logits.shape
        dev = self.markov_w2.device
        logits = to_dev(logits, dev)
        seed = to_dev(params["dspark_seed_ids"], dev)
        if getattr(self, "_markov_w1_dev", None) is None:
            self._markov_w1_dev = to_dev(self.markov_w1.embedding.weight.data, dev)
        w2 = self.markov_w2
        out = torch.empty((b, s + 1), dtype = torch.long, device = dev)
        out[:, 0] = seed[:, -1]
        embs = []
        has_mm = lm.mm_ranges is not None
        for i in range(s):
            emb = F.embedding(out[:, i], self._markov_w1_dev).half()
            embs.append(emb)
            bias = w2.forward(emb.unsqueeze(1), params)
            step_logits = logits[:, i] + bias[:, 0].float()
            if has_mm:
                step_logits = lm.apply_multimax(step_logits)
            out[:, i + 1] = torch.argmax(step_logits, dim = -1)

        cdev = self.confidence.device
        xpre = to_dev(params["dspark_prenorm"], cdev).half()
        me = to_dev(torch.stack(embs, dim = 1), cdev).half()
        conf = self.confidence.forward(torch.cat((xpre, me), dim = -1), params)
        cs = torch.sigmoid(conf.float().squeeze(-1))
        if self._conf_stats is not None:
            self._conf_stats.append(cs[0].tolist())
        keep = cs >= self.draft_conf_threshold
        lens = torch.cumprod(keep.to(torch.int32), dim = 1).sum(dim = 1)
        params["draft_confidence_len"] = int(lens.max().item())
        return out

    @override
    def unload(self):
        if self.own_embed is not None:
            self.own_embed.unload()
            self.own_embed = None
        if self.own_head is not None:
            self.own_head.unload()
            self.own_head = None
        self.input_layer.own_embed = None
        self._markov_w1_dev = None
        super().unload()

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        return prepare_for_attn(input_ids, params)

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        raise NotImplementedError("MTP draft model does not have its own chat template")

    def default_load_shape_dtype(self, chunk_size):
        return (1, 1), torch.long

    def default_load_params(self, max_chunk_size):
        return {}
