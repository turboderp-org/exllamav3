from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from typing_extensions import override
from tokenizers import Tokenizer as HFTokenizer

from . import row_table
from .hyperconnections import hc_flush
from .module import Module
from .ngram_embedding import NGramEmbedding
from ..util.nemosand_manifest import NemoSandManifest

"""
NemoSand M4-Sparse Engram support for NemoChonk: recipient-to-donor token bridge for an external
layer-1 DeepSeek-V4.1 Engram table.

Recipient token ids map to raw byte pieces through a byte-level HF tokenizer. Each position scans
its last seven previous recipient tokens for the latest control token (id below the cutoff), then
retokenizes the resulting eight-token suffix independently with the donor tokenizer and maps the
donor ids through the pinned int64 token map. The latest four mapped donor ids are left-padded to
four canonical ids; these windows feed the existing NGramEmbedding hash, row lookup and cache. Raw
recipient history stays separate from donor state, and no recipient vocabulary is changed.

Limits: layer 1 only, no layer maps, no MTP, no vision and no tensor parallel.
"""


def _bytes_to_unicode() -> dict[int, str]:
    # GPT-2 byte-level alphabet used by HF byte-level tokenizers
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}

# llama.cpp tokenizes a window into a fixed 256-token buffer and reports a negative count past it, which the
# reference treats as an empty window rather than a truncated one
_MAX_WINDOW_TOKENS = 256


def _llama_utf8_text(data: bytes) -> str:
    # llama.cpp's lenient UTF-8 decoder yields one U+FFFD per malformed byte, while Python's
    # bytes.decode("utf-8", "replace") collapses a broken sequence into one replacement character
    out = []
    i = 0
    n = len(data)
    while i < n:
        b0 = data[i]
        if b0 < 0x80:
            out.append(chr(b0))
            i += 1
            continue
        if 0xC2 <= b0 <= 0xDF:
            need = 1
        elif 0xE0 <= b0 <= 0xEF:
            need = 2
        elif 0xF0 <= b0 <= 0xF4:
            need = 3
        else:
            out.append("\ufffd")
            i += 1
            continue
        if i + need >= n:
            out.append("\ufffd")
            i += 1
            continue
        valid = True
        for j in range(1, need + 1):
            if (data[i + j] & 0xC0) != 0x80:
                valid = False
                break
        if valid:
            if need == 1:
                cp = ((b0 & 0x1F) << 6) | (data[i + 1] & 0x3F)
            elif need == 2:
                cp = ((b0 & 0x0F) << 12) | ((data[i + 1] & 0x3F) << 6) | (data[i + 2] & 0x3F)
                valid = cp >= 0x800 and not (0xD800 <= cp <= 0xDFFF)
            else:
                cp = (
                    ((b0 & 0x07) << 18)
                    | ((data[i + 1] & 0x3F) << 12)
                    | ((data[i + 2] & 0x3F) << 6)
                    | (data[i + 3] & 0x3F)
                )
                valid = 0x10000 <= cp <= 0x10FFFF
        if valid:
            out.append(chr(cp))
            i += need + 1
        else:
            out.append("\ufffd")
            i += 1
    return "".join(out)


def _recipient_hf_tokenizer(tokenizer):
    hf = getattr(tokenizer, "tokenizer", None)
    if hf is None:
        hf = tokenizer
    if not hasattr(hf, "id_to_token"):
        raise ValueError("recipient_tokenizer must be an HF tokenizer or expose one as .tokenizer")
    return hf


def _donor_hf_tokenizer(tokenizer) -> HFTokenizer:
    if isinstance(tokenizer, (str, os.PathLike)):
        tokenizer = HFTokenizer.from_file(os.fspath(tokenizer))
    if not isinstance(tokenizer, HFTokenizer):
        raise ValueError("donor_tokenizer must be an HF Tokenizer or a tokenizer.json path")
    tokenizer.no_truncation()
    tokenizer.no_padding()
    # parse_special = false in llama.cpp still recognizes added USER_DEFINED tokens; HF splits
    # special tokens into their text pieces instead when encode_special_tokens is true
    tokenizer.encode_special_tokens = True
    return tokenizer


def _load_token_map(token_map) -> tuple[list[int], int]:
    if isinstance(token_map, (str, os.PathLike)):
        arr = np.fromfile(os.fspath(token_map), dtype = np.int64)
    elif isinstance(token_map, torch.Tensor):
        arr = token_map.detach().cpu().to(torch.int64).numpy()
    else:
        try:
            arr = np.asarray(token_map, dtype = np.int64)
        except (TypeError, ValueError, OverflowError) as e:
            raise ValueError("donor_token_map must be a 129280-entry int64 mapping") from e
    size = NemoSandManifest.TOKEN_MAP_SIZE
    if arr.shape != (size,):
        raise ValueError(f"donor_token_map must have shape ({size},), got {arr.shape}")
    if np.any(arr < -1):
        raise ValueError("donor_token_map contains mapped ids below -1")
    pad = int(arr[NemoSandManifest.PAD_TOKEN_ID])
    if pad != NemoSandManifest.PAD_MAPPED_ID:
        raise ValueError(
            f"donor_token_map[{NemoSandManifest.PAD_TOKEN_ID}] is {pad}, "
            f"expected {NemoSandManifest.PAD_MAPPED_ID}"
        )
    return arr.tolist(), pad


class NemoSandBridge:

    def __init__(
        self,
        recipient_tokenizer,
        donor_tokenizer,
        donor_token_map,
        control_cutoff: int = 1000,
    ):
        if not isinstance(control_cutoff, int) or isinstance(control_cutoff, bool) or control_cutoff < 0:
            raise ValueError("control_cutoff must be a non-negative integer")
        self.control_cutoff = control_cutoff
        self.ngram_size = NemoSandManifest.NGRAM_SIZE
        self.window_tokens = 8
        self.context_tokens = self.window_tokens - 1
        self._recipient_tokenizer = _recipient_hf_tokenizer(recipient_tokenizer)
        self._donor_tokenizer = _donor_hf_tokenizer(donor_tokenizer)
        self._token_map, self.pad_mapped = _load_token_map(donor_token_map)
        self._piece_cache = {}

    def _is_control(self, token_id: int) -> bool:
        return token_id < 0 or token_id < self.control_cutoff

    def _piece(self, token_id: int) -> bytes:
        raw = self._piece_cache.get(token_id)
        if raw is not None:
            return raw
        text = self._recipient_tokenizer.id_to_token(token_id)
        if text is None:
            raw = b""
        else:
            out = bytearray()
            for ch in text:
                b = _BYTE_DECODER.get(ch)
                if b is None:
                    out.extend(ch.encode("utf-8"))
                else:
                    out.append(b)
            raw = bytes(out)
        self._piece_cache[token_id] = raw
        return raw

    def _window(self, raw: bytes) -> list[int]:
        pad = self.pad_mapped
        win = [pad, pad, pad, pad]
        if not raw:
            return win
        text = _llama_utf8_text(raw)
        ids = self._donor_tokenizer.encode(text, add_special_tokens = False).ids
        if len(ids) > _MAX_WINDOW_TOKENS:
            return win
        recent = ids[-4:] if len(ids) > 4 else ids
        for offset, donor_id in enumerate(reversed(recent)):
            if donor_id < 0 or donor_id >= len(self._token_map):
                break
            mapped = self._token_map[donor_id]
            if mapped < 0:
                break
            win[3 - offset] = mapped
        return win

    def build_windows(
        self,
        prev_ids: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Recipient history -> (windows, keep mask) for NGramEmbedding(segment = False).

        prev_ids: (batch, 7) CPU int64 preceding token ids (-1 padded at sequence start).
        input_ids: (batch, sequence) CPU int64 token ids.
        Returns windows (batch * sequence, 4) CPU int64 and keep (batch, sequence) float32.
        """
        if prev_ids.dim() != 2 or prev_ids.shape[1] != self.context_tokens:
            raise ValueError(
                f"prev_ids must have shape [batch, {self.context_tokens}], got {tuple(prev_ids.shape)}"
            )
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids must have shape [batch, sequence], got {tuple(input_ids.shape)}")
        if prev_ids.shape[0] != input_ids.shape[0]:
            raise ValueError(
                f"prev_ids batch {prev_ids.shape[0]} does not match input_ids batch {input_ids.shape[0]}"
            )
        prev = prev_ids.to("cpu", torch.int64).contiguous().tolist()
        inp = input_ids.to("cpu", torch.int64).contiguous().tolist()
        batch = len(inp)
        seq = len(inp[0]) if batch else input_ids.shape[1]
        windows_out = []
        keep_out = []
        pad = self.pad_mapped
        for b in range(batch):
            hist = prev[b] + inp[b]
            keep_row = []
            for j in range(seq):
                p = self.context_tokens + j
                cur = hist[p]
                if self._is_control(cur):
                    windows_out.append([pad, pad, pad, pad])
                    keep_row.append(0.0)
                    continue
                start = p - self.context_tokens
                for k in range(p - 1, start - 1, -1):
                    if self._is_control(hist[k]):
                        start = k + 1
                        break
                raw = b"".join(self._piece(hist[k]) for k in range(start, p + 1))
                windows_out.append(self._window(raw))
                keep_row.append(1.0)
            keep_out.append(keep_row)
        windows = torch.tensor(windows_out, dtype = torch.int64).view(batch * seq, 4)
        keep = torch.tensor(keep_out, dtype = torch.float32).view(batch, seq)
        return windows, keep


def _nemosand_gate(
    x: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    w_gate: torch.Tensor,
    alpha: float,
    tau: float,
    stream_mask: torch.Tensor,
    keep: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    x_in = x.float()
    key = key.float()
    value = value.float()
    x_norm = x_in * torch.rsqrt(x_in.pow(2).mean(dim = -1, keepdim = True) + eps)
    key_norm = key * torch.rsqrt(key.pow(2).mean(dim = -1, keepdim = True) + eps)
    dot = ((x_norm * key_norm) * w_gate).sum(dim = -1) / math.sqrt(x_in.shape[-1])
    mag = torch.sqrt(torch.clamp(dot.abs(), min = 1e-6))
    sign = torch.where(dot >= 0.0, torch.ones_like(dot), -torch.ones_like(dot))
    gate = torch.sigmoid(mag * sign)
    gate = torch.clamp(gate - tau, min = 0.0)
    gate = gate * alpha * stream_mask * keep.unsqueeze(-1)
    return x_in + value.unsqueeze(-2) * gate.unsqueeze(-1)


class NemoSandPreBlock(Module):
    def __init__(self, config, manifest: NemoSandManifest):
        super().__init__(config = config, key = "nemosand", qmap = None)
        self.manifest = manifest
        self.hidden_size = config.hidden_size
        self.num_streams = config.wide_residual_num_streams
        if self.num_streams != len(manifest.stream_mask):
            raise ValueError(
                f"NemoSandPreBlock expects {len(manifest.stream_mask)} residual streams, "
                f"config has {self.num_streams}"
            )
        self.alpha = float(manifest.alpha)
        self.tau = float(manifest.tau)
        self.stream_mask = None
        self.bridge = None
        self.kv_w = None
        self.gate_w = None
        table_key = NemoSandManifest.WEIGHT_KEY.rsplit(".", 1)[0]
        self.ple_embedding = NGramEmbedding(
            config = config,
            key = table_key,
            ngram_size = manifest.ngram_size,
            heads_per_ngram = manifest.heads_per_ngram,
            ple_embed_dim = NemoSandManifest.NUM_HEADS * NemoSandManifest.EMBED_DIM,
            eos_token_id = NemoSandManifest.PAD_TOKEN_ID,
            stream_from_disk = True,
            out_dtype = torch.float,
            head_vocab_sizes = manifest.head_vocab_sizes,
            layer_multipliers = manifest.layer_multipliers,
            segment = False,
        )
        self.register_submodule(self.ple_embedding)
        self.caps.update({"prefetch_ids": True})

    @override
    def optimizer_targets(self):
        return []

    @override
    def weights_numel(self):
        return 0

    def _init_bridge(self):
        tokenizer_path = os.path.join(self.config.directory, "tokenizer.json")
        if not os.path.isfile(tokenizer_path):
            raise ValueError(f"Recipient tokenizer not found for NemoSand bridge: {tokenizer_path}")
        recipient_tokenizer = HFTokenizer.from_file(tokenizer_path)
        self.bridge = NemoSandBridge(
            recipient_tokenizer,
            self.manifest.donor_tokenizer,
            self.manifest.token_map,
        )

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        self._init_bridge()
        cols = NemoSandManifest.NUM_HEADS * NemoSandManifest.EMBED_DIM
        kv_rows = (self.num_streams + 1) * self.hidden_size
        kv_path = os.path.abspath(self.manifest.kv_f16_path)
        kv_bytes = kv_rows * cols * 2
        if not os.path.isfile(kv_path) or os.path.getsize(kv_path) != kv_bytes:
            raise ValueError(f"NemoSand adapter kv_f16 must be {kv_rows}x{cols} float16 at {kv_path}")
        gate_path = os.path.abspath(self.manifest.gate_f32_path)
        gate_bytes = self.num_streams * self.hidden_size * 4
        if not os.path.isfile(gate_path) or os.path.getsize(gate_path) != gate_bytes:
            raise ValueError(
                f"NemoSand adapter gate_f32 must be {self.num_streams}x{self.hidden_size} float32 at {gate_path}"
            )
        kv = torch.from_file(kv_path, shared = False, size = kv_rows * cols, dtype = torch.float16)
        self.kv_w = kv.view(kv_rows, cols).to(device = device, dtype = torch.float32).contiguous()
        gate = torch.from_file(gate_path, shared = False, size = self.num_streams * self.hidden_size, dtype = torch.float32)
        self.gate_w = gate.view(self.num_streams, self.hidden_size).to(device = device).contiguous()
        self.stream_mask = torch.tensor(self.manifest.stream_mask, dtype = torch.float32, device = device)

    @override
    def unload(self):
        self.bridge = None
        self.kv_w = None
        self.gate_w = None
        self.stream_mask = None
        super().unload()

    @override
    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        if "hc_pending" in params and x.device != self.device:
            hc_flush(params)
        return super().prepare_for_device(x, params)

    def _windows(self, input_ids: torch.Tensor, params: dict):
        if self.bridge is None:
            raise RuntimeError("NemoSandPreBlock is not loaded")
        if input_ids.dim() != 2:
            raise ValueError(f"NemoSandPreBlock expects 2-D input_ids, got {tuple(input_ids.shape)}")
        prev = params.get("prev_ids")
        if prev is None:
            position = params.get("position", 0)
            seqlens = params.get("cache_seqlens")
            at_start = not bool((torch.as_tensor(position) != 0).any())
            if seqlens is not None:
                at_start = at_start and not bool((torch.as_tensor(seqlens) != 0).any())
            if not at_start:
                raise ValueError("NemoSandPreBlock requires prev_ids for forwards past position 0")
            prev = torch.full((input_ids.shape[0], 7), -1, dtype = torch.long)
        return self.bridge.build_windows(prev, input_ids)

    @override
    def prefetch(self, input_ids: torch.Tensor, params: dict):
        if not row_table.PREFETCH_ENABLED or input_ids.numel() < row_table.PREFETCH_MIN_TOKENS:
            return
        windows, _ = self._windows(input_ids, params)
        self.ple_embedding.prefetch(windows)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        hc_flush(params)
        if x.dim() != 4 or x.shape[2] != self.num_streams or x.shape[3] != self.hidden_size:
            raise ValueError(
                f"NemoSandPreBlock expects stream stack [batch, sequence, {self.num_streams}, "
                f"{self.hidden_size}], got {tuple(x.shape)}"
            )
        input_ids = params.get("input_ids")
        if input_ids is None:
            raise ValueError("NemoSandPreBlock requires params['input_ids']")
        if input_ids.shape != x.shape[:2]:
            raise ValueError(
                f"NemoSandPreBlock input_ids shape {tuple(input_ids.shape)} does not match "
                f"stream stack {tuple(x.shape[:2])}"
            )
        if x.shape[0] * x.shape[1] == 0:
            return x.float()
        windows, keep = self._windows(input_ids, params)
        emb = self.ple_embedding.forward(windows, params, out_dtype = torch.float).view(
            x.shape[0], x.shape[1], -1
        )
        kv = F.linear(emb, self.kv_w).view(
            x.shape[0], x.shape[1], self.num_streams + 1, self.hidden_size
        )
        key = kv[:, :, :self.num_streams, :]
        value = kv[:, :, self.num_streams, :]
        out = _nemosand_gate(
            x,
            key,
            value,
            self.gate_w,
            self.alpha,
            self.tau,
            self.stream_mask,
            keep.to(device = x.device, dtype = torch.float32),
        )
        return out if out_dtype is None else out.to(out_dtype)
