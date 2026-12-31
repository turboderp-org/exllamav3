from __future__ import annotations
import torch
from ...model.config import Config
from .exl3_lib.quantize import frac_k, preapply_had_l_, preapply_had_r_, had_k, had_n
from ...ext import exllamav3_ext as ext
from ...util.tensor import g_tensor_cache
from ...util.backend import (
    INT8_PREFILL_MODE,
    ROCM,
    auto_reconstruct_threshold as _backend_reconstruct_threshold,
    compute_capability,
    gfx_arch,
)
import os
from ...util import profile_opt

AUTO_RECONSTRUCT_THRESHOLD = 128
MAX_RECONSTRUCT_SLICE_N = 32768
INT8_RECONSTRUCT_SLICE_N = int(os.environ.get("EXL3_INT8_SLICE_N", "32768"))
RECONSTRUCT_SLICE_GRANULARITY_N = 128

no_fused_reconstruct = os.environ.get("EXL3_NO_FUSED_RECONSTRUCT", "0") != "0"
# INT8 Tensor-Core prefill path (CUDA-only, mul1 codebook):
#   0: disabled (FP16 reconstruct + hgemm_recon)
#   1: custom mma.m16n8k32 GEMM with fused output Hadamard epilogue (default on CUDA sm_80+, zero int32 scratch)
#   2: cublasLtMatmul INT8->INT32 + separate Hadamard dequant (for A/B comparison)
int8_prefill_mode = INT8_PREFILL_MODE
int8_prefill_max_k = float(os.environ.get("EXL3_INT8_PREFILL_MAX_K", "5"))

class LinearEXL3:

    quant_type: str = "exl3"

    def __init__(
        self,
        config: Config | None,
        in_features: int,
        out_features: int,
        scale: torch.Tensor | None = None,
        su: torch.Tensor | None = None,
        sv: torch.Tensor | None = None,
        suh: torch.Tensor | None = None,
        svh: torch.Tensor | None = None,
        trellis: torch.Tensor | None = None,
        mcg: torch.Tensor | None = None,
        mul1: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
        transformers_fix: bool = False,
        key: str | None = None
    ):
        assert scale is None, "scale is no longer used"
        assert su is not None or suh is not None, "either su (packed) or suh (unpacked) is required"
        assert sv is not None or svh is not None, "either sv (packed) or svh (unpacked) is required"
        assert trellis is not None, "trellis is required"
        if su is not None: assert su.dtype == torch.int16, "su is wrong datatype"
        if sv is not None: assert sv.dtype == torch.int16, "sv is wrong datatype"
        if suh is not None: assert suh.dtype == torch.half, "suh is wrong datatype"
        if svh is not None: assert svh.dtype == torch.half, "svh is wrong datatype"
        assert trellis.dtype == torch.int16, "trellis is wrong datatype"
        assert len(trellis.shape) == 3, "trellis must have dim = 3"

        if bias is not None and bias.dtype == torch.float: bias = bias.to(torch.half)

        # Not a Module subclass, so the config-or-NullConfig default doesn't apply here; TP imports pass
        # config=None and forward() reads config.infer_params
        if config is None:
            from ...model.config import NullConfig
            config = NullConfig()
        self.config = config
        self.transformers_fix = transformers_fix
        self.key = key

        # self.scale = scale.item()
        self.su = None
        self.sv = None
        self.suh = suh if suh is not None else self.unpack_bf(su)
        self.svh = svh if svh is not None else self.unpack_bf(sv)
        self.trellis = trellis
        # Bitrate from the tile width: 16 * K uint16 per tile, 16 * K + 8 for half-integer K (mul1 only)
        K = trellis.shape[-1] / 16
        self.K = int(K) if float(K).is_integer() else K
        self.frac = frac_k(self.K)
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.swap_device = None
        self.out_dtype = out_dtype
        self.default_out_dtype = out_dtype or torch.half

        self.mcg_tensor = mcg
        self.mul1_tensor = mul1
        self.mcg = self.mcg_tensor is not None
        self.mul1 = self.mul1_tensor is not None
        assert self.frac is None or self.mul1, f"{key}: half-integer bitrate {self.K} requires the mul1 codebook"

        self._fused_reconstruct = None
        self._fused_reconstruct_min_rows = 1024
        self._reconstruct_threshold_cache = None
        self._reconstruct_threshold_mode = None
        self.bsz1_xh_args = (self.trellis.device, (1, self.in_features), torch.half)
        # K is the bitrate (int, or float for the half-integer rates); the C++ side decomposes it
        self.bc = ext.BC_LinearEXL3(
            self.trellis,
            self.suh,
            self.svh,
            self.K,
            self.bias,
            self.mcg,
            self.mul1,
            g_tensor_cache.get(*self.bsz1_xh_args)
        )


    def unload(self):
        # g_tensor_cache.drop(*self.bsz1_xh_args)
        pass


    def get_tensors(self, key: str):
        return {
            f"{key}.{subkey}": tensor.contiguous()
            for subkey, tensor in [
                ("su", self.su),
                ("sv", self.sv),
                ("suh", self.suh),
                ("svh", self.svh),
                ("trellis", self.trellis),
                ("bias", self.bias),
                ("mcg", self.mcg_tensor),
                ("mul1", self.mul1_tensor),
            ] if tensor is not None
        }


    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:

        if "ovr" in params:
            ovr = params["ovr"]
            if self.key in ovr and ovr[self.key].inner is not self:
                return ovr[self.key].forward(x, params, out_dtype)

        # The EXL3 kernels read x as contiguous rows; a strided view (e.g. a head-group slice
        # of a wider tensor) would be silently misread as interleaved garbage. Producers are
        # responsible for contiguity (a silent copy here would hide a hot-path inefficiency
        # and break CUDA-graph address stability)
        assert x.is_contiguous(), f"LinearEXL3 {self.key}: non-contiguous input {tuple(x.shape)}"

        reconstruct = params.get("reconstruct")
        if not reconstruct:
            rows = x.numel() // x.shape[-1]
            if rows <= self.auto_reconstruct_threshold() or self.config.infer_params.no_reconstruct:
                dtype = out_dtype or self.default_out_dtype
                return self.bc.run_alloc(x, self.out_features, dtype == torch.float)

        return self.reconstruct_hgemm(x, out_dtype)


    def unpack_bf(self, bitfield: torch.Tensor):
        # For some reason this operation causes a GPU assert on Transformers. Running on CPU seems to fix it
        device = bitfield.device
        if self.transformers_fix:
            bitfield = bitfield.cpu()

        # (Only used for full reconstruct and loading old models, not during inference)
        bitfield = bitfield.view(torch.uint16).to(torch.int)
        masks = (1 << torch.arange(16)).to(bitfield.device)
        expanded = (bitfield.unsqueeze(-1) & masks) > 0
        expanded = expanded.flatten()
        # NOT torch.where with CPU scalar tensors: that path misses the device guard when the
        # condition lives on a non-current device (observed on torch 2.11.0+cu130) — the kernel
        # launches on the current device's context, faults there, silently zero-fills the output
        # and leaves every other device in the process unusable. Map bool -> {-1, +1} arithmetically
        expanded = 1.0 - expanded.to(torch.float16) * 2.0
        return expanded.contiguous().to(device)


    def _int8_prefill_eligible(self) -> bool:
        if int8_prefill_mode == 0 or not getattr(ext, "HAS_INT8_PREFILL", False):
            return False
        if not (self.mul1 and not self.mcg and self.K <= int8_prefill_max_k):
            return False
        if self.in_features % 128 != 0 or self.out_features % 128 != 0:
            return False
        if int8_prefill_mode == 1:
            if ROCM:
                arch = gfx_arch(self.trellis.device)
                if not arch.startswith(("gfx11", "gfx12")):
                    return False
            elif compute_capability(self.trellis.device) < (8, 0):
                return False
        return True


    def auto_reconstruct_threshold(self) -> int:
        if self._reconstruct_threshold_mode != int8_prefill_mode or self._reconstruct_threshold_cache is None:
            self._reconstruct_threshold_mode = int8_prefill_mode
            self._reconstruct_threshold_cache = _backend_reconstruct_threshold(
                self.trellis.device,
                self.in_features,
                self.out_features,
                self._int8_prefill_eligible(),
            )
        return self._reconstruct_threshold_cache


    def can_int8_prefill(self, rows: int, params: dict) -> bool:
        if not self._int8_prefill_eligible():
            return False
        if "ovr" in params:
            ovr = params["ovr"]
            if self.key in ovr and ovr[self.key].inner is not self:
                return False
        if not params.get("reconstruct"):
            if rows <= self.auto_reconstruct_threshold() or self.config.infer_params.no_reconstruct:
                return False
        return True


    def reconstruct_igemm_quantized(
        self,
        xq: torch.Tensor,
        row_scales: torch.Tensor,
        out_shape: tuple,
        out_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        rows = xq.shape[0]
        y = torch.empty(out_shape, dtype = out_dtype or self.default_out_dtype, device = xq.device)
        y_ = y.view(rows, self.out_features)

        max_slice = max(128, (INT8_RECONSTRUCT_SLICE_N // 128) * 128)
        if self.out_features <= max_slice:
            slice_n = self.out_features
        else:
            # Balanced slices (128-aligned) to avoid a tiny SM-starving tail slice
            n_slices = (self.out_features + max_slice - 1) // max_slice
            slice_n = ((self.out_features + n_slices - 1) // n_slices + 127) // 128 * 128
        max_n = min(self.out_features, slice_n)
        wq_ = g_tensor_cache.get_scratch(self.trellis.device, max_n * self.in_features, torch.int8, "int8_wq", rows)
        use_fused_igemm = (int8_prefill_mode == 1)
        c_i32_ = None if use_fused_igemm else g_tensor_cache.get_scratch(xq.device, rows * max_n, torch.int32, "int8_c32", rows)

        for n_start in range(0, self.out_features, slice_n):
            n_end = min(n_start + slice_n, self.out_features)
            n_slice = n_end - n_start
            wq = wq_[:self.in_features * n_slice].view(n_slice, self.in_features)
            w_scale = ext.reconstruct_int8_slice(wq, self.trellis, self.K, False, True, n_start)
            y_slice = y_ if (n_start == 0 and n_end == self.out_features) else y_[:, n_start:n_end]
            svh_slice = self.svh if (n_start == 0 and n_end == self.out_features) else self.svh[n_start:n_end]
            if use_fused_igemm:
                ext.igemm_had_dequant(xq, wq, y_slice, row_scales, svh_slice, w_scale)
            else:
                c_i32 = c_i32_[:rows * n_slice].view(rows, n_slice)
                ext.igemm_recon(xq, wq, c_i32)
                ext.had_r_128_dequant_int32(c_i32, y_slice, row_scales, svh_slice, w_scale)

        if self.bias is not None:
            y += self.bias
        return y


    def reconstruct_hgemm(self, x: torch.Tensor, out_dtype):

        shape = x.shape
        rows = x.numel() // shape[-1]
        out_shape = shape[:-1] + (self.out_features,)
        x = x.view(rows, self.in_features)

        if self._int8_prefill_eligible() and x.dtype == torch.half:
            xc = x if x.is_contiguous() else x.contiguous()
            xq = g_tensor_cache.get_scratch(xc.device, rows * self.in_features, torch.int8, "int8_xq", rows).view(rows, self.in_features)
            row_scales = g_tensor_cache.get_scratch(xc.device, rows, torch.float32, "int8_rs", rows)
            ext.had_r_128_quant_int8(xc, xq, row_scales, self.suh, 1.0)
            return self.reconstruct_igemm_quantized(xq, row_scales, out_shape, out_dtype)

        y = torch.empty(out_shape, dtype = out_dtype or self.default_out_dtype, device = x.device)
        y_ = y.view(rows, self.out_features)

        # Fused path: reconstruct emits ORIGINAL-basis weights (both Hadamards + sign
        # vectors folded into the memory-bound reconstruct kernel), so the gemm runs on the
        # raw input and the standalone input/output had_r_128 launches disappear (~14% of
        # long-chunk prefill GPU time). Requires 128-divisible dims (always true for EXL3
        # tensors: both sides are had-transformed at quant time)
        if self._fused_reconstruct is None:
            self._fused_reconstruct = (
                self.in_features % 128 == 0 and self.out_features % 128 == 0
                and not no_fused_reconstruct
            )
            # On sm_80+ CUDA, MMA reconstruct_had_slice costs ~1.2x plain reconstruct (vs
            # ~2.5-4x for the SIMT path on < sm_80 / ROCm), shifting breakeven down to ~128 rows
            self._fused_reconstruct_min_rows = (
                128 if (not ROCM and compute_capability(self.trellis.device) >= (8, 0)) else 1024
            )
            # On gfx1201 (Navi 48), rocBLAS Tensile hits slow NN fallbacks on dense prefill shapes
            # (-12.5% to -42.4% with transposed reconstruct_had_slice_t + PyTorch torch.mm TN);
            # gfx1200 and gfx1100 stay on NN where hgemm_recon is faster.
            self._rocm_recon_nt = (
                gfx_arch(self.trellis.device) == "gfx1201" and hasattr(ext, "reconstruct_had_slice_t")
            )

        use_fused = self._fused_reconstruct and rows >= self._fused_reconstruct_min_rows

        if use_fused:
            xh = x
        else:
            xh = torch.empty_like(x)
            ext.had_r_128(x, xh, self.suh, None, 1.0)

        use_nt = use_fused and self._rocm_recon_nt and y_.dtype == torch.half and xh.dtype == torch.half
        if self.out_features <= MAX_RECONSTRUCT_SLICE_N:
            if use_nt:
                w = torch.empty((self.out_features, self.in_features), dtype = torch.half, device = self.trellis.device)
                ext.reconstruct_had_slice_t(w, self.trellis, self.suh, self.svh, self.K, self.mcg, self.mul1, 0)
                torch.mm(xh, w.t(), out = y_)
            else:
                w = torch.empty((self.in_features, self.out_features), dtype = torch.half, device = self.trellis.device)
                if use_fused:
                    ext.reconstruct_had_slice(w, self.trellis, self.suh, self.svh, self.K, self.mcg, self.mul1, 0)
                else:
                    self._reconstruct_inner(w, 0)
                ext.hgemm_recon(xh, w, y_)
        else:
            numel_ = self.in_features * MAX_RECONSTRUCT_SLICE_N
            w_ = torch.empty((numel_,), dtype = torch.half, device = self.trellis.device)
            for n_start in range(0, self.out_features, MAX_RECONSTRUCT_SLICE_N):
                n_end = min(n_start + MAX_RECONSTRUCT_SLICE_N, self.out_features)
                numel = self.in_features * (n_end - n_start)
                if use_nt:
                    w = w_[:numel].view(n_end - n_start, self.in_features)
                    ext.reconstruct_had_slice_t(
                        w, self.trellis, self.suh, self.svh[n_start:], self.K, self.mcg, self.mul1, n_start)
                    torch.mm(xh, w.t(), out = y_[:, n_start:n_end])
                else:
                    w = w_[:numel].view(self.in_features, n_end - n_start)
                    if use_fused:
                        ext.reconstruct_had_slice(
                            w, self.trellis, self.suh, self.svh[n_start:], self.K, self.mcg, self.mul1, n_start)
                    else:
                        self._reconstruct_inner(w, n_start)
                    ext.hgemm_recon(xh, w, y_[:, n_start:n_end])

        if not use_fused:
            ext.had_r_128(y_, y_, None, self.svh, 1.0)

        if self.bias is not None:
            y += self.bias
        return y


    def _reconstruct_inner(self, w: torch.Tensor, n_start: int):
        """Rotated-basis weight slice (in_features, w.shape[1]) from packed columns n_start.."""
        if n_start == 0 and w.shape[1] == self.out_features:
            ext.reconstruct(w, self.trellis, self.K, self.mcg, self.mul1)
        else:
            ext.reconstruct_slice(w, self.trellis, self.K, self.mcg, self.mul1, n_start)

    def reconstruct_columns(self, cols: torch.Tensor, out: torch.Tensor, max_blocks: int = 64):
        """
        Original-basis weight columns (in_features, len(cols)) for the given column indices, written into out.
        A column leaves the trellis only together with its 128-wide output Hadamard block, so the blocks holding
        at least one requested column are reconstructed (rotated basis) into a stacked buffer, the Hadamards and
        sign/scale vectors are applied to the stack as in get_weight_tensor, and the columns are gathered. Blocks
        are processed in groups to bound the fp32 transient
        """
        k = self.in_features
        order = torch.argsort(cols)
        sorted_cols = cols[order]
        blocks = torch.unique_consecutive(sorted_cols // 128)
        block_list = blocks.tolist()
        suh = self.suh.unsqueeze(1)
        for g in range(0, len(block_list), max_blocks):
            grp = block_list[g:g + max_blocks]
            # The kernel writes a contiguous (k, 128) slab; the stack is re-laid as (k, blocks * 128) afterwards
            stack = torch.empty((len(grp), k, 128), dtype = torch.half, device = self.trellis.device)
            for bi, b in enumerate(grp):
                ext.reconstruct_slice(stack[bi], self.trellis, self.K, self.mcg, self.mul1, b * 128)
            w = stack.permute(1, 0, 2).reshape(k, 128 * len(grp))
            w = preapply_had_l_(w, had_k)
            w *= suh
            w = preapply_had_r_(w, had_n)
            svh_idx = (torch.tensor(grp, device = w.device).unsqueeze(1) * 128 + torch.arange(128, device = w.device)).view(-1)
            w *= self.svh[svh_idx].unsqueeze(0)
            # Requested columns inside this group: block index -> stacked offset
            lo, hi = grp[0] * 128, (grp[-1] + 1) * 128
            sel = ((sorted_cols >= lo) & (sorted_cols < hi)).nonzero().squeeze(1)
            pos = torch.searchsorted(torch.tensor(grp, device = w.device), sorted_cols[sel] // 128) * 128 + sorted_cols[sel] % 128
            out[:, order[sel]] = w[:, pos]


    def get_inner_weight_tensor(self, n_offset: int = 0, n_features: int | None = None):
        w = torch.empty((self.in_features, self.out_features), dtype = torch.half, device = self.trellis.device)
        self._reconstruct_inner(w, 0)
        return w


    def get_weight_tensor(self):
        # suh = self.unpack_bf(self.su).unsqueeze(1)
        suh = self.unpack_bf(self.su).unsqueeze(1) if self.su else self.suh.unsqueeze(1)
        svh = self.unpack_bf(self.sv).unsqueeze(0) if self.sv else self.svh.unsqueeze(0)
        w = self.get_inner_weight_tensor()
        w = preapply_had_l_(w, had_k)
        w *= suh
        w = preapply_had_r_(w, had_n)
        w *= svh
        # w *= self.scale
        return w


    def get_bias_tensor(self) -> torch.Tensor | None:
        return self.bias


    # Swap tensors to CPU (to free some space while quantizing)
    def swap_cpu(self):
        if self.swap_device is not None:
            return
        self.swap_device = self.trellis.device
        if self.su is not None: self.su = self.su.cpu()
        if self.sv is not None: self.sv = self.sv.cpu()
        if self.suh is not None: self.suh = self.suh.cpu()
        if self.svh is not None: self.svh = self.svh.cpu()
        if self.trellis is not None: self.trellis = self.trellis.cpu()
        if self.bias is not None: self.bias = self.bias.cpu()


    def unswap_cpu(self):
        if self.swap_device is None:
            return
        if self.su is not None: self.su = self.su.to(self.swap_device)
        if self.sv is not None: self.sv = self.sv.to(self.swap_device)
        if self.suh is not None: self.suh = self.suh.to(self.swap_device)
        if self.svh is not None: self.svh = self.svh.to(self.swap_device)
        if self.trellis is not None: self.trellis = self.trellis.to(self.swap_device)
        if self.bias is not None: self.bias = self.bias.to(self.swap_device)
        self.swap_device = None


    def tp_export(self, plan, producer):
        return {
            "cls": LinearEXL3,
            "in_features": self.in_features,
            "out_features": self.out_features,
            "suh": producer.send(self.suh),
            "svh": producer.send(self.svh),
            "trellis": producer.send(self.trellis),
            "bias": producer.send(self.bias),
            "mcg": producer.send(self.mcg_tensor),
            "mul1": producer.send(self.mul1_tensor),
            "out_dtype": self.out_dtype,
        }


    @staticmethod
    def tp_import_split(local_context, exported, plan, split):
        consumer = local_context["consumer"]
        id_suh = exported["suh"]
        id_svh = exported["svh"]
        id_trellis = exported["trellis"]
        id_bias = exported["bias"]
        mcg = consumer.recv(exported["mcg"], cuda = True)
        mul1 = consumer.recv(exported["mul1"], cuda = True)

        if split is not None:
            split_out, first, last = split
        else:
            split_out, first, last = True, 0, exported["out_features"]

        if split_out:
            suh = consumer.recv(id_suh, cuda = True)
            svh = consumer.recv(id_svh, cuda = True, slice_dim = 0, first = first, last = last)
            trellis = consumer.recv(id_trellis, cuda = True, slice_dim = 1, first = first // 16, last = last // 16)
            bias = consumer.recv(id_bias, cuda = True, slice_dim = 0, first = first, last = last)
            in_features = exported["in_features"]
            out_features = last - first
        else:
            suh = consumer.recv(id_suh, cuda = True, slice_dim = 0, first = first, last = last)
            svh = consumer.recv(id_svh, cuda = True)
            trellis = consumer.recv(id_trellis, cuda = True, slice_dim = 0, first = first // 16, last = last // 16)
            bias = consumer.recv(id_bias, cuda = True) if first == 0 else None
            in_features = last - first
            out_features = exported["out_features"]

        module = LinearEXL3(
            config = None,
            in_features = in_features,
            out_features = out_features,
            scale = None,
            su = None,
            sv = None,
            suh = suh,
            svh = svh,
            trellis = trellis,
            mcg = mcg,
            mul1 = mul1,
            bias = bias,
            out_dtype = exported["out_dtype"],
        )
        return module


    @staticmethod
    def tp_import_split_3(local_context, exported, plan, split_0, split_1, split_2, dbg = False):
        return LinearEXL3.tp_import_split_n(local_context, exported, plan, [split_0, split_1, split_2], dbg)


    @staticmethod
    def tp_import_split_n(local_context, exported, plan, splits, dbg = False):
        consumer = local_context["consumer"]
        id_suh = exported["suh"]
        id_svh = exported["svh"]
        id_trellis = exported["trellis"]
        id_bias = exported["bias"]
        mcg = consumer.recv(exported["mcg"], cuda = True)
        mul1 = consumer.recv(exported["mul1"], cuda = True)

        svh_ = []
        trellis_ = []
        bias_ = []
        in_features = 0
        out_features = 0

        for split in splits:
            assert split is not None
            split_out, first, last = split
            assert split_out

            suh = consumer.recv(id_suh, cuda = True)
            svh = consumer.recv(id_svh, cuda = True, slice_dim = 0, first = first, last = last)
            trellis = consumer.recv(id_trellis, cuda = True, slice_dim = 1, first = first // 16, last = last // 16)
            bias = consumer.recv(id_bias, cuda = True, slice_dim = 0, first = first, last = last)
            in_features = exported["in_features"]
            out_features += last - first
            svh_.append(svh)
            trellis_.append(trellis)
            bias_.append(bias)

        svh = torch.cat(svh_, dim = 0)
        trellis = torch.cat(trellis_, dim = 1)
        bias = torch.cat(bias_, dim = 0) if bias_[0] is not None else None

        module = LinearEXL3(
            config = None,
            in_features = in_features,
            out_features = out_features,
            scale = None,
            su = None,
            sv = None,
            suh = suh,
            svh = svh,
            trellis = trellis,
            mcg = mcg,
            mul1 = mul1,
            bias = bias,
            out_dtype = exported["out_dtype"],
        )
        return module
