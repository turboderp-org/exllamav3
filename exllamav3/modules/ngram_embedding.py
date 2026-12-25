from __future__ import annotations
import os
from typing_extensions import override
import torch
from ..model.config import Config
from ..ext import exllamav3_ext as ext
from . import Module
from .row_table import RowTable, PREFETCH_MIN_TOKENS
from .quant.exl3_lib.ngram_codec import ROW_DIM, mul1_codebook, dequant_rows, words_per_row

"""
Hashed n-gram embedding table (Qwen3.8-Flash-Next ple_embedding and kin): maps each token position
to (ngram_size - 1) * heads_per_ngram hash-table rows and concatenates them into one feature vector.

The table is enormous (tens of billions of parameters), so streaming is a first-class mode: by
default the table's tensors are never loaded, and the module gathers only the rows a forward
pass actually touches (see RowTable). The module is quantization-agnostic:

    <key>.trellis                  -> exl3_ngram_trellis format (util/convert_ngram.py)
    <key>.weight / .shard_N.weight -> unquantized source table

crossed with resident (RAM) or streamed (disk) storage gives four load modes, all returning
identical results for the same table contents.
"""


def _find_nth_prime_after(start: int, count: int) -> int:
    # mirrors the reference implementation used to derive the per-head vocab sizes
    def is_prime(v):
        if v < 2: return False
        if v % 2 == 0: return v == 2
        for d in range(3, int(v ** 0.5) + 1, 2):
            if v % d == 0: return False
        return True
    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p):
            p += 1
    return p


class NGramEmbedding(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        ngram_size: int,
        heads_per_ngram: int,
        ple_embed_dim: int,
        eos_token_id: int,
        stream_from_disk: bool | None = None,
        out_dtype: torch.dtype | None = torch.half,
        qmap: str | None = None,
        head_vocab_sizes: list | None = None,
        layer_multipliers: list | None = None,
        segment: bool = True,
        fp8_rows: bool = False,
    ):
        super().__init__(config, key, None)
        assert qmap is None, "NGramEmbedding quantizes via util/convert_ngram.py, not the qmap pipeline"

        self.ngram_size = ngram_size
        self.context_len = ngram_size - 1
        self.heads_per_ngram = heads_per_ngram
        self.num_heads = (ngram_size - 1) * heads_per_ngram
        self.ple_embed_dim = ple_embed_dim
        self.head_dim = ple_embed_dim // self.num_heads
        self.eos_token_id = eos_token_id
        # segment False (Hy4): eos_token_id only pads the start of a sequence, an n-gram is free to span
        # a later occurrence of it. The hash then looks for a boundary id no token carries
        self.segment = segment
        self.boundary_id = eos_token_id if segment else -1
        # fp8_rows (Hy4): the model reads every row through a per-row e4m3 round trip (scale amax / 448).
        # Applied to unquantized source rows; a quantized table encodes the rounded rows
        self.fp8_rows = fp8_rows
        # None: defer to config.infer_params.ngram_stream_from_disk at load time (the load-time
        # option; also EXL3_NGRAM_STREAM). An explicit bool here overrides it
        self.stream_from_disk = stream_from_disk
        self.out_dtype = out_dtype
        self.hash_params = (head_vocab_sizes, layer_multipliers)

        self.table = None
        self.scale = None
        self.weight_scale = None
        self.K = None               # None for an unquantized table
        self.num_rows = 0
        self.head_bias = None
        self.head_offsets = None
        self.head_vocab_sizes = None
        self.layer_multipliers = None
        self.codebook = None
        self.tp_ram = (False, False)    # (held in RAM, locked) as requested at load; forwarded by tp_export
        self.tp_cache_mb = 0
        self._disjoint_heads = False

        self.caps.update({"prefer_cpu": True})

    @property
    def mode(self):
        """"trellis_disk" | "trellis_ram" | "fp16_disk" | "fp16_ram", None when not loaded"""
        if self.table is None:
            return None
        return ("trellis" if self.K else "fp16") + ("_disk" if self.table.on_disk else "_ram")

    @property
    def prefetch_stats(self):
        return self.table.prefetch_stats

    @override
    def optimizer_targets(self):
        return []

    def _load_aux(self, names: dict[str, str]):
        stc = self.config.stc
        def get(name, optional = False):
            # no_defer: these are consumed (copied) during load(), before a deferred load pass
            # would have filled them
            t = stc.get_tensor(name, "cpu", optional = True, allow_bf16 = True, no_defer = True)
            if t is None and not optional:
                raise ValueError(f"Required tensor {name} not found for {self.key}")
            return t
        # The hashing runs on the CPU (where the token ids live), so the hash parameters stay
        # host-side; only the dequant bias goes to the device
        self.head_offsets = get(names["offsets"]).long().contiguous()
        self.head_vocab_sizes = get(names["sizes"]).long().contiguous()
        self.layer_multipliers = get(names["multipliers"]).long().contiguous()
        bias = get(names["bias"], optional = True) if "bias" in names else None
        self.head_bias = bias.half().contiguous().to(self.device) if bias is not None else None
        assert self.head_offsets.shape[0] == self.num_heads, \
            f"{self.key}: head_offsets holds {self.head_offsets.shape[0]} rows for {self.num_heads} heads"
        # The dequant kernel indexes the bias by the per-row head id, which is bounded by the head
        # count the config implies; the tensor's own row count has to match or a malformed
        # checkpoint reads past it (issue #525)
        assert self.head_bias is None or self.head_bias.shape[0] == self.num_heads, \
            f"{self.key}: head_bias holds {self.head_bias.shape[0]} rows for {self.num_heads} heads"
        # These were buffered reads of the table file. On Windows a buffered file object (even a
        # closed one, for a few seconds) throttles the unbuffered row gathers on the same file, so
        # release the loader's handle now rather than at the end of the load
        for f in {stc.tensor_file_map[n] for n in names.values() if n in stc.tensor_file_map}:
            stc.release_file(f)
        self._check_disjoint_heads()

    def _check_disjoint_heads(self):
        if self.head_offsets is None or self.head_vocab_sizes is None:
            self._disjoint_heads = False
            return
        offs = self.head_offsets.tolist()
        szs = self.head_vocab_sizes.tolist()
        self._disjoint_heads = (
            len(offs) == self.num_heads
            and all(s > 0 for s in szs)
            and all(offs[h - 1] + szs[h - 1] <= offs[h] for h in range(1, len(offs)))
        )

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        stc = self.config.stc
        parent = self.key.rsplit(".", 1)[0]

        table = RowTable.find(stc, self.key, "trellis")
        quantized = table is not None
        if quantized:
            self._load_aux({
                "offsets": f"{self.key}.head_offsets",
                "sizes": f"{self.key}.head_vocab_sizes",
                "multipliers": f"{self.key}.layer_multipliers",
                "bias": f"{self.key}.head_bias",
            })
            self.scale = None
            self.weight_scale = None
            self.codebook = mul1_codebook(device)
        else:
            # unquantized source table
            table = RowTable.find(stc, self.key, "weight")
            if table is None:
                raise ValueError(f"No .trellis, .weight or .shard_N.weight tensors found for {self.key}")
            if self.hash_params[0] is None:
                self._load_aux({
                    "offsets": f"{parent}.ngram_heads_offsets",
                    "sizes": f"{parent}.ngram_heads_vocab_sizes",
                    "multipliers": f"{parent}.layer_multipliers",
                })
            else:
                self.head_vocab_sizes = torch.tensor(self.hash_params[0], dtype = torch.long)
                self.layer_multipliers = torch.tensor(self.hash_params[1], dtype = torch.long)
                self.head_offsets = self.head_vocab_sizes.cumsum(0) - self.head_vocab_sizes
                self._check_disjoint_heads()
            self.scale = RowTable.find(stc, self.key, "scale")
            ws_key = f"{self.key}.weight_scale"
            ws = stc.get_tensor(ws_key, "cpu", optional = True, allow_bf16 = True, no_defer = True)
            if ws is not None:
                assert ws.is_floating_point() and ws.numel() == 1, \
                    f"{ws_key}: expected scalar float weight_scale, got shape {tuple(ws.shape)} dtype {ws.dtype}"
                self.weight_scale = float(ws.float().item())
                ws_stc = stc.find_stc(ws_key)
                if ws_key in ws_stc.tensor_file_map:
                    stc.release_file(ws_stc.tensor_file_map[ws_key])
            else:
                self.weight_scale = None

        infer_params = getattr(self.config, "infer_params", None)
        lock = infer_params is not None and infer_params.ngram_lock
        stream_from_disk = self.stream_from_disk
        if stream_from_disk is None:
            stream_from_disk = infer_params.ngram_stream_from_disk if infer_params is not None else True
        cache_mb = (
            infer_params.ngram_cache_mb if infer_params is not None
            else max(0, int(os.environ.get("EXL3_NGRAM_CACHE_MB") or ("256" if os.name == "nt" else "0")))
        )
        loading_for_tp = getattr(self.config, "loading_for_tp", False)
        self.tp_ram = (not stream_from_disk or lock, lock)
        self.tp_cache_mb = cache_mb if (stream_from_disk and not lock) else 0
        if self.tp_ram[0] and loading_for_tp:
            # Loading only to export for TP: the rank that imports the module reads the table into its own
            # RAM (tp_export), a copy here would be read and dropped again
            stream_from_disk, lock = True, False
        table.open(stc, stream_from_disk and not lock, allow_bf16 = not quantized,
                   what = f"n-gram table {self.key} held in RAM (--ngram_ram)", lock = lock)
        self._set_table(table, quantized)
        if self.scale is not None:
            self.scale.open(stc, stream_from_disk and not lock, lock = lock)
        if not loading_for_tp and stream_from_disk and not lock and cache_mb > 0:
            self._enable_ram_cache(cache_mb)

    def _enable_ram_cache(self, cache_mb: int):
        if cache_mb <= 0 or self.table is None or not self.table.on_disk:
            return
        budget = int(cache_mb) * 1024 * 1024
        if self.scale is not None and self.scale.on_disk:
            # Split the total budget proportionally across the value and scale tables so both get
            # matching row capacity and combined RAM stays within cache_mb
            tb = self.table.num_rows * self.table.stores[0].row_bytes
            sb = self.scale.num_rows * self.scale.stores[0].row_bytes
            total = tb + sb
            if total > 0:
                scale_budget = max(0, int(budget * sb // total))
                self.table.enable_cache(budget_bytes = budget - scale_budget)
                self.scale.enable_cache(budget_bytes = scale_budget)
                return
        self.table.enable_cache(budget_bytes = budget)

    def _set_table(self, table: RowTable, quantized: bool):
        self.table = table
        self.num_rows = table.num_rows
        self.K = (table.row_words - 1) * 16 // self.head_dim if quantized else None
        assert table.row_words == (words_per_row(self.K, self.head_dim) if quantized else self.head_dim), \
            f"{self.key}: table rows do not hold {self.head_dim}-D embeddings"

    @override
    def unload(self):
        if self.table is not None:
            self.table.close()
        if self.scale is not None:
            self.scale.close()
        self.table = None
        self.scale = None
        self.weight_scale = None
        self.device = None
        self.K = None
        self.head_bias = None
        self.head_offsets = None
        self.head_vocab_sizes = None
        self.layer_multipliers = None
        self.codebook = None

    @override
    def get_tensors(self):
        # The table is never resident as a whole in the general case; export/compile of this
        # module is handled by the conversion pipeline (util/convert_ngram.py), not here
        return {}

    @override
    def weights_numel(self):
        return self.num_rows * self.head_dim

    def tp_export(self, plan, producer):
        """
        Tensor-parallel: the export carries the table's location plus the small hashing/dequant
        parameters. The rank that imports the module streams rows from disk through its own
        handles, or, if the load asked for the table in RAM (--ngram_ram / --ngram_lock), reads it
        into its own RAM (and locks it), so the load-time option also applies under TP. The main
        process keeps only the handles in that case (Config.loading_for_tp).
        """
        assert self.table is not None, "Cannot export module for TP before loading."
        return {
            "cls": NGramEmbedding,
            "kwargs": {
                "key": self.key,
                "ngram_size": self.ngram_size,
                "heads_per_ngram": self.heads_per_ngram,
                "ple_embed_dim": self.ple_embed_dim,
                "eos_token_id": self.eos_token_id,
                "out_dtype": self.out_dtype,
                "segment": self.segment,
                "fp8_rows": self.fp8_rows,
            },
            "table": self.table.export(self.config.stc),
            "ram": self.tp_ram[0],
            "lock": self.tp_ram[1],
            "cache_mb": self.tp_cache_mb,
            # DeepSeek-V4.1: FP8 rows with an E8M0 scale table beside them, streamed the same way
            "scale": self.scale.export(self.config.stc) if self.scale is not None else None,
            "weight_scale": self.weight_scale,
            "quantized": self.K is not None,
            "head_offsets": producer.send(self.head_offsets),
            "head_vocab_sizes": producer.send(self.head_vocab_sizes),
            "layer_multipliers": producer.send(self.layer_multipliers),
            "head_bias": producer.send(self.head_bias) if self.head_bias is not None else None,
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        device = local_context["device"]
        module = NGramEmbedding(config = None, **exported["kwargs"], stream_from_disk = True)
        module.device = device
        ram, lock = exported.get("ram", False), exported.get("lock", False)
        cache_mb = exported.get("cache_mb", 0)
        module._set_table(RowTable.from_export(exported["table"], ram, lock), exported["quantized"])
        module.scale = RowTable.from_export(exported["scale"], ram, lock) if exported.get("scale") is not None else None
        module.weight_scale = exported.get("weight_scale")
        if not (ram or lock) and cache_mb > 0:
            module._enable_ram_cache(cache_mb)
        module.head_offsets = consumer.recv(exported["head_offsets"], cuda = False).long().contiguous()
        module.head_vocab_sizes = consumer.recv(exported["head_vocab_sizes"], cuda = False).long().contiguous()
        module.layer_multipliers = consumer.recv(exported["layer_multipliers"], cuda = False).long().contiguous()
        module.head_bias = consumer.recv(exported["head_bias"], cuda = True) if exported.get("head_bias") is not None else None
        module._check_disjoint_heads()
        if module.K:
            module.codebook = mul1_codebook(device)
        return module

    def _decode_raw(self, raw: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
        rows = raw.float()
        if self.weight_scale is not None:
            rows = rows * self.weight_scale
        if self.fp8_rows:
            rows = self._fp8_round_trip(rows)
        if scale is not None:
            rows = (rows.view(rows.shape[0], scale.shape[1], -1) * scale.unsqueeze(-1)).view(rows.shape[0], -1)
        return rows

    def fetch_rows(self, uids: torch.Tensor, out_dtype: torch.dtype = torch.half) -> torch.Tensor:
        """Unique row indices (any device) -> decoded (N, head_dim) rows on the module's device.
        Reference form of the row pipeline (torch codec); forward() runs the fast path."""
        uids_cpu = uids.to("cpu", torch.int64)
        raw = self.table.fetch(uids_cpu).to(self.device)
        if self.K:
            heads = (torch.searchsorted(self.head_offsets.to(self.device),
                                        uids.to(self.device, torch.int64),
                                        right = True) - 1).clamp(0, self.num_heads - 1)
            rows = dequant_rows(raw, self.K, self.codebook, self.head_bias.float()[heads])
        else:
            scale = None
            if self.scale is not None:
                scale = (self.scale.fetch(uids_cpu).to(self.device).float() - 127.0).exp2()
            rows = self._decode_raw(raw, scale)
        return rows.to(out_dtype)

    @staticmethod
    def _fp8_round_trip(rows: torch.Tensor) -> torch.Tensor:
        """Per-row e4m3 round trip, in fp32: the reference runs it in the model dtype, where the
        division and the product round a second time"""
        rows = rows.float()
        fmax = torch.finfo(torch.float8_e4m3fn).max
        scale = rows.abs().amax(dim = -1, keepdim = True).clamp(min = 1e-12) / fmax
        return (rows / scale).clamp(-fmax, fmax).to(torch.float8_e4m3fn).float() * scale

    def _shift_right_ignore_eos(self, token_ids: torch.Tensor, shift: int) -> torch.Tensor:
        # mirrors the reference implementation: n-grams never span an eos boundary; positions
        # whose shifted source would cross one read eos instead
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device = token_ids.device)
        eos_positions = torch.where(token_ids == self.boundary_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim = 1).values
        previous_eos = torch.cat(
            [eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim = 1)
        position_in_segment = positions.unsqueeze(0) - (previous_eos + 1)
        source_positions = positions - shift
        gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
        shifted = token_ids.gather(dim = 1, index = gather_positions)
        valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    def compute_ngram_ids(self, token_history: torch.Tensor, out_len: int) -> torch.Tensor:
        """
        token_history: (bsz, context + seq_len) token ids including the (ngram_size - 1) tokens
        preceding the sequence (eos-padded at the start of a new sequence).
        Returns (bsz, out_len, num_heads) global table row indices for the last out_len positions.
        """
        th = token_history.long()
        shifted = [self._shift_right_ignore_eos(th, s) for s in range(self.ngram_size)]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            lo = (ngram - 2) * self.heads_per_ngram
            hi = lo + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0].to(th.device)
            for position in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[position] * self.layer_multipliers[position].to(th.device))
            sizes = self.head_vocab_sizes[lo:hi].to(th.device)
            offsets = self.head_offsets[lo:hi].to(th.device)
            blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes.view(1, 1, -1)) + offsets.view(1, 1, -1))
        return torch.cat(blocks, dim = -1)[:, -out_len:]

    def embed_ids(self, ngram_ids: torch.Tensor, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        """(bsz, seq_len, num_heads) row indices -> (bsz, seq_len, ple_embed_dim) on device.
        Reference form; forward() runs the fast path."""
        bsz, seq_len, H = ngram_ids.shape
        flat = ngram_ids.reshape(-1)
        uids, inverse = torch.unique(flat, return_inverse = True)
        rows = self.fetch_rows(uids, out_dtype or self.out_dtype or torch.half)
        out = rows[inverse.to(self.device)]
        return out.view(bsz, seq_len, H * self.head_dim)

    def forward_reference(self, x: torch.Tensor, params: dict,
                          out_dtype: torch.dtype | None = None) -> torch.Tensor:
        """Pure-torch reference pipeline (hashing + codec), kept for tests and A/B."""
        out_len = x.shape[1] - self.context_len
        ngram_ids = self.compute_ngram_ids(x, out_len)
        return self.embed_ids(ngram_ids, out_dtype)

    # ---- fast path -----------------------------------------------------------------------------
    #
    # Hashing, eos segmentation and dedup run in one C++ call on the CPU; the table stages the
    # unique rows and the GPU trellis dequant kernel (or a plain upcast for unquantized tables)
    # decodes them. The model stages each chunk before its first layers are issued (prefetch()),
    # so a cold gather overlaps block 0 instead of stalling at this layer. Decode-sized inputs
    # stay inline: their 16-row gathers are already parallel preads.

    def _resolve(self, history: torch.Tensor, pin) -> tuple:
        seq_len = history.shape[1] - self.context_len
        U = ext.ngram_hash_cpu(
            history, seq_len,
            self.layer_multipliers, self.head_offsets, self.head_vocab_sizes,
            self.heads_per_ngram, self.boundary_id,
            pin.uids, pin.inverse, pin.heads)
        fast_decode = (history.shape[0] == 1 and seq_len == 1 and self._disjoint_heads)
        pin.identity_heads = fast_decode
        return pin.uids[:U], fast_decode

    def _decode(self, packed: torch.Tensor, pin, U: int) -> torch.Tensor:
        if not self.K:
            scale = None
            if self.scale is not None:
                scale = self.scale.lookup(pin.uids[:U], U, lambda ids, _: (ids, True),
                                          lambda r, *_: (r.float() - 127.0).exp2(), packed.device)
            return self._decode_raw(packed, scale)
        heads = None if pin.identity_heads else pin.heads[:U].to(packed.device, non_blocking = True)
        rows = torch.empty((U, self.head_dim), dtype = torch.half, device = packed.device)
        ext.ngram_dequant(packed, self.K, heads, self.head_bias, rows, False)
        return rows

    def prefetch(self, history: torch.Tensor):
        """
        Stage the rows for a coming forward over `history`, the exact (bsz, context + seq) id
        history that forward() will receive, on a worker thread. Decode-sized inputs are ignored.
        """
        if self.table is None or history.dim() != 2:
            return
        n = history.shape[0] * (history.shape[1] - self.context_len)
        if n >= PREFETCH_MIN_TOKENS:
            self.table.prefetch(history, n * self.num_heads, self._resolve)

    def prefetch_decode(self, history: torch.Tensor):
        """Lightweight C++ async decode prefetch for disk-streamed tables (decode-sized inputs:
        single tokens, speculative verification and small batches)."""
        if self.table is None or not self.table.on_disk or history.dim() != 2:
            return
        n = history.shape[0] * (history.shape[1] - self.context_len)
        if 0 < n < PREFETCH_MIN_TOKENS:
            self.table.prefetch_decode(history, n * self.num_heads, self._resolve)

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        """
        x: (bsz, context + seq_len) token history (CPU in the hot path); returns embeddings for
        the last seq_len = x.shape[1] - context_len positions, on the module's device.
        """
        out_len = x.shape[1] - self.context_len
        ids = x if (x.device.type == "cpu" and x.dtype == torch.int64 and x.is_contiguous()) \
            else x.to("cpu", torch.int64).contiguous()
        bsz = ids.shape[0]
        H = self.num_heads
        out = self.table.lookup(ids, bsz * out_len * H, self._resolve, self._decode, self.device)
        target_dtype = out_dtype or self.out_dtype or torch.half
        out = out.view(bsz, out_len, H * self.head_dim)
        return out if out.dtype == target_dtype else out.to(target_dtype)
