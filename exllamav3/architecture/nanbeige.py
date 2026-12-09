from __future__ import annotations
from typing_extensions import override
import torch
from .llama import LlamaConfig, LlamaModel
from ..modules import RMSNorm

# Nanbeige (e.g. Nanbeige4.3-3B). Reference: Nanbeige/Nanbeige4.3-3B modeling_nanbeige.py.
#
# - Llama-style decoder layers (GQA, RoPE NeoX, RMSNorm, SwiGLU) run for num_loops passes
#   (e.g. 22 physical layers x 2 loops = 44 virtual layers)
# - Passes share weights while each (layer, pass) keeps its own KV cache slot via config.layer_map
# - Unless skip_loop_final_norm is True, model.norm runs at the end of each pass before entering
#   the next loop pass, as well as before lm_head on the final pass


class _LoopRMSNorm(RMSNorm):
    """
    RMSNorm reused between loop passes and before lm_head.
    Intermediate passes run with layer_instance > 0 and emit fp32 into the next pass's residual
    stream; the final pass runs with layer_instance == 0 (or unset) and emits fp16 for lm_head.
    """

    @override
    def forward(
        self,
        x: torch.Tensor,
        params,
        out_dtype: torch.dtype | None = None,
        residual: torch.Tensor | None = None,
        residual_in: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if params and (params.get("layer_instance") or 0) > 0:
            norm_params = params
            if self.key in params.get("export_state_norm_keys", ()):
                norm_params = {k: v for k, v in params.items() if k != "export_state_norm_keys"}
            return super().forward(
                x,
                norm_params,
                out_dtype = out_dtype or torch.float,
                residual = residual,
                residual_in = residual_in,
            )
        return super().forward(
            x,
            params,
            out_dtype = out_dtype,
            residual = residual,
            residual_in = residual_in,
        )

    @override
    def tp_export(self, plan, producer):
        raise NotImplementedError("TP is not supported for _LoopRMSNorm")


class NanbeigeConfig(LlamaConfig):
    arch_string = "NanbeigeForCausalLM"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            derived_model = {"text": NanbeigeModel},
            **kwargs
        )

        # Match modeling_nanbeige._get_num_loops: non-empty loop_loss_weights overrides num_loops
        loop_loss_weights = self.read_cfg(list, "loop_loss_weights", None)
        self.num_loops = len(loop_loss_weights) + 1 if loop_loss_weights else self.read_cfg(int, "num_loops", 1)
        assert self.num_loops >= 1, "Nanbeige: num_loops must be positive"
        self.skip_loop_final_norm = self.read_cfg(bool, "skip_loop_final_norm", False)

    def loop_layer_map(self) -> list[int] | None:
        if self.num_loops <= 1:
            return None
        return list(range(self.num_hidden_layers)) * self.num_loops

    def loop_tap_exports(self, target_layer_ids: list[int]) -> list[tuple[int, int]]:
        """
        Map 0-based virtual layer outputs (DFlash2 target_layer_ids across unrolled loop layers)
        to (physical_layer_idx, instance) export pairs.
        """
        if not target_layer_ids:
            raise ValueError("DFlash2 target_layer_ids must not be empty")
        if len(set(target_layer_ids)) != len(target_layer_ids):
            raise ValueError("DFlash2 target_layer_ids must be unique")
        visits = self.loop_layer_map()
        if not visits:
            if any(not 0 <= v < self.num_hidden_layers for v in target_layer_ids):
                raise ValueError("DFlash2 target_layer_ids contains a layer outside the target model")
            return [(v, 0) for v in target_layer_ids]
        if any(not 0 <= v < len(visits) for v in target_layer_ids):
            raise ValueError("DFlash2 target_layer_ids contains a layer outside the target model")
        return [(visits[v], visits[:v].count(visits[v])) for v in target_layer_ids]


class NanbeigeModel(LlamaModel):
    config_class = NanbeigeConfig

    def __init__(
        self,
        config: NanbeigeConfig,
        **kwargs
    ):
        loop_map = config.loop_layer_map()
        assert not config.layer_map_str and config.layer_map in (None, loop_map), \
            "Nanbeige: the layer map is fixed by the model's loop configuration"
        config.layer_map = loop_map

        super().__init__(config, **kwargs)

        if loop_map and not config.skip_loop_final_norm:
            norm_idx = self.logit_layer_idx - 1
            self.modules[norm_idx] = _LoopRMSNorm(
                config = config,
                key = "model.norm",
                rms_norm_eps = config.rms_norm_eps,
                out_dtype = torch.half,
            )

    @override
    def prepare_layer_map(self):
        super().prepare_layer_map()
        c = self.config
        if not self.layer_map() or c.skip_loop_final_norm:
            return

        # Insert model.norm between consecutive loop passes (layer_instance > 0 -> fp32 output)
        # while keeping the final norm before lm_head at layer_instance == 0 (fp16 output)
        norm_idx = self.logit_layer_idx - 1
        norm_mod = self.modules[norm_idx]
        n = c.num_hidden_layers
        relayered = []
        block_pos = 0
        pass_idx = 0
        for entry in self.fwd_modules:
            relayered.append(entry)
            mod, _, _ = entry
            if mod.layer_idx is not None:
                block_pos += 1
                if block_pos == n:
                    block_pos = 0
                    pass_idx += 1
                    if pass_idx < c.num_loops:
                        relayered.append((norm_mod, pass_idx, norm_idx))
        self.fwd_modules = relayered

    @override
    def conversion_schedule(self):
        # Looped layers quantize on their last pass against Hessians accumulated across every pass
        c = self.config
        if c.loop_layer_map() is None:
            return super().conversion_schedule()
        first = self.first_block_idx
        last_block_end = first + c.num_hidden_layers
        norm_idx = self.logit_layer_idx - 1
        steps = [(i, 0, "full") for i in range(first)]
        for p in range(c.num_loops):
            mode = "full" if p == c.num_loops - 1 else "capture"
            steps += [(i, p, mode) for i in range(first, last_block_end)]
            if not c.skip_loop_final_norm:
                if p < c.num_loops - 1:
                    steps.append((norm_idx, p + 1, "capture"))
                else:
                    steps.append((norm_idx, 0, "full"))
        if c.skip_loop_final_norm:
            steps += [(i, 0, "full") for i in range(last_block_end, len(self.modules))]
        else:
            steps += [(i, 0, "full") for i in range(last_block_end, len(self.modules)) if i != norm_idx]
        return steps

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        p = ""
        if system_prompt:
            p += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        p += f"<|im_start|>user\n{prompt}<|im_end|>\n"
        p += f"<|im_start|>assistant\n"
        return p
