from __future__ import annotations

import math
import os
from collections import deque
from copy import copy

import torch
import torch.nn.functional as F
from typing_extensions import override
from tokenizers import Tokenizer as HFTokenizer

from . import row_table
from .hyperconnections import hc_flush
from .module import Module
from .ngram_embedding import NGramEmbedding
from ..loader.nemosand import EMBED_DIM, PAD, TABLE, NemoSandAdapter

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


def _byte_decoder():
    # GPT-2 maps non-printing bytes to consecutive code points starting at U+0100.
    decoder = {chr(b): b for b in range(256) if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255}
    missing = (b for b in range(256) if chr(b) not in decoder)
    for i, b in enumerate(missing, 256):
        decoder[chr(i)] = b
    return decoder


_BYTE_DECODER = _byte_decoder()
_INVALID_BYTES = dict.fromkeys(range(0xDC80, 0xDD00), "\ufffd")

# llama.cpp tokenizes a window into a fixed 256-token buffer and reports a negative count past it, which the
# reference treats as an empty window rather than a truncated one
_MAX_WINDOW_TOKENS = 256


class NemoSandBridge:
    context_tokens = 7

    def __init__(self, recipient_tokenizer, donor_tokenizer: str, donor_token_map):
        self._recipient_tokenizer = recipient_tokenizer
        self._donor_tokenizer = HFTokenizer.from_file(donor_tokenizer)
        self._donor_tokenizer.no_truncation()
        self._donor_tokenizer.no_padding()
        # Match llama.cpp parse_special = false while retaining USER_DEFINED tokens.
        self._donor_tokenizer.encode_special_tokens = True
        self._token_map = donor_token_map
        self._piece_cache = {}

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
        win = [PAD] * 4
        if not raw:
            return win
        # Preserve one replacement per malformed byte, including an incomplete UTF-8 suffix.
        text = raw.decode("utf-8", "surrogateescape")
        if not text.isascii():
            text = text.translate(_INVALID_BYTES)
        ids = self._donor_tokenizer.encode(text, add_special_tokens = False).ids
        if len(ids) > _MAX_WINDOW_TOKENS:
            return win
        for offset in range(min(4, len(ids))):
            donor_id = ids[-1 - offset]
            if donor_id < 0 or donor_id >= len(self._token_map):
                break
            mapped = self._token_map[donor_id]
            if mapped < 0:
                break
            win[3 - offset] = int(mapped)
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
        for b in range(batch):
            pieces = deque(maxlen = self.context_tokens + 1)
            keep_row = []
            for i, token in enumerate(prev[b] + inp[b]):
                keep = token >= 1000
                if keep:
                    pieces.append(self._piece(token))
                else:
                    pieces.clear()
                if i >= self.context_tokens:
                    windows_out.append(self._window(b"".join(pieces)))
                    keep_row.append(keep)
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
    def __init__(self, config, adapter: NemoSandAdapter):
        super().__init__(config = config, key = "nemosand", qmap = None)
        self.adapter = adapter
        self.hidden_size = config.hidden_size
        self.num_streams = config.wide_residual_num_streams
        if self.num_streams != len(adapter.stream_mask):
            raise ValueError(f"NemoSand expects three residual streams, got {self.num_streams}")
        self.alpha = adapter.alpha
        self.tau = adapter.tau
        self.stream_mask = None
        self.bridge = None
        self.kv_w = None
        self.gate_w = None
        # Only the n-gram lookup sees the donor shard. The recipient loader stays untouched.
        donor = copy(config)
        donor.stc = adapter.stc
        self.ple_embedding = NGramEmbedding(
            config = donor,
            key = TABLE,
            ngram_size = 4,
            heads_per_ngram = 8,
            ple_embed_dim = EMBED_DIM,
            eos_token_id = PAD,
            stream_from_disk = True,
            out_dtype = torch.float,
            head_vocab_sizes = adapter.head_vocab_sizes,
            layer_multipliers = adapter.layer_multipliers,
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

    @override
    def load(self, device: torch.device, **kwargs):
        if self.config.infer_params.ngram_lock:
            raise ValueError("NemoSand must stream from disk, disable EXL3_NGRAM_LOCK")
        tokenizer_path = os.path.join(self.config.directory, "tokenizer.json")
        if not os.path.isfile(tokenizer_path):
            raise ValueError(f"Recipient tokenizer not found for NemoSand bridge: {tokenizer_path}")
        self.bridge = NemoSandBridge(HFTokenizer.from_file(tokenizer_path), self.adapter.tokenizer, self.adapter.token_map)
        super().load(device, **kwargs)
        kv_rows = (self.num_streams + 1) * self.hidden_size
        kv = torch.from_file(self.adapter.kv, size = kv_rows * EMBED_DIM, dtype = torch.float16)
        self.kv_w = kv.view(kv_rows, EMBED_DIM).to(device = device, dtype = torch.float32)
        gate = torch.from_file(self.adapter.gate, size = self.num_streams * self.hidden_size, dtype = torch.float32)
        self.gate_w = gate.view(self.num_streams, self.hidden_size).to(device = device)
        self.stream_mask = torch.tensor(self.adapter.stream_mask, dtype = torch.float32, device = device)

    @override
    def unload(self):
        self.bridge = None
        self.kv_w = None
        self.gate_w = None
        self.stream_mask = None
        super().unload()
        self.adapter.stc.close()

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
