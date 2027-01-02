from __future__ import annotations
import torch
import numpy as np
import hashlib, os, re, threading
from array import array
from collections import OrderedDict
from tokenizers import Tokenizer as HFTokenizer, models
from ..util import synchronized
from ..util.file import maybe_read_json
from ..model.config import Config
from ..model.moe_cpu_affinity import sync_host_torch_threads
from functools import lru_cache, cached_property
from contextlib import contextmanager
from typing import TYPE_CHECKING
from ..util import profile_opt
if TYPE_CHECKING:
    from . import MMEmbedding

# The Rust backend's thread pool stays off by default (it is a per-call setting the library reads from
# the environment, and the warning it prints after a fork is noise for host applications); the long-input
# path below turns it on around its own batched call only
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Long inputs are cut into chunks and encoded as one parallel batch: the backend's single-sequence encode
# is single-threaded, and on a long prompt the batch is an order of magnitude faster. A cut may only fall
# on a pre-token boundary, or the chunked ids differ from the whole-text ids and a growing prompt then
# reuses none of its cached prefix -- and which positions are boundaries is a property of the tokenizer
# rather than of the text. A run of newlines is one on most pre-tokenizers seen (issue #564: a CRLF blank
# line, which some tokenizers fuse into a single token); but a tokenizer whose pieces span whitespace
# fuses a whitespace-only line like "\\n \\n" into one token too, so even the cut after the whole newline
# run sits inside it (issue #599). Rather than keep up a list of the whitespace kinds that fuse, which
# has now missed twice, the tokenizer is asked about the cuts it is about to get: a cut on a boundary
# leaves the ids of a short window across it unchanged. A cut that fails is dropped and the chunks around
# it merge; a prompt none of whose cuts survives encodes whole, single-threaded, and correct. Checking is
# a batched call of its own: the cut just past each run's newlines is windowed first, and only the other
# candidates of the groups that fail it (the run start, the run end) take a second batch, so a tokenizer
# whose newline-end cut always survives pays 1024 checked chars per 16384 chunked one, and a failing
# group pays its second batch (up to 2048 more) on top
_CHUNK_MIN_CHARS = 32768
_CHUNK_TARGET_CHARS = 16384
_CHUNK_MAX = 128
# Chars of text on each side of a cut for that check, comfortably past the longest piece of a vocabulary
# (128 chars in the tokenizers of the corpus), so no piece straddling a cut can hide outside the window.
# The check is evidence rather than proof: a backend splits a pre-token as a whole, and one that reaches
# past the window can come out differently in the window than in the whole text. With the usual
# pre-tokenizers the pre-tokens that long at a cut are runs of whitespace, so a candidate whose window is
# all whitespace on one side is not taken (see `_verified_cuts`). A backend with no pre-tokenizer, or a
# Unigram one (its Viterbi spans the whole pre-token), keeps that risk on long unbroken runs of other text
_CHUNK_WINDOW = 256
# Tokens of chunks whose ids are kept, 4 bytes each: prompts often share most of their text with an earlier one, and the
# ids of a chunk are its own
_CHUNK_CACHE_TOKENS = 4 << 20


def _chunk_step(n: int, target: int = _CHUNK_TARGET_CHARS, max_chunks: int = _CHUNK_MAX) -> int:
    """Distance between the cuts of a text of `n` characters. It only ever doubles: one that follows `n` would move
    every cut when a prompt grows, and none of its chunks would be found again"""
    while n // target > max_chunks:
        target *= 2
    return target


def _cut_positions(text: str, target: int = _CHUNK_TARGET_CHARS, max_chunks: int = _CHUNK_MAX) -> list[list[int]]:
    """Positions to cut `text` at, one group of candidates per cut point, about every `target` characters,
    in check preference order: for the first newline at or past the target, where the newlines of the
    whitespace run it belongs to end -- the cut the old splitter always used, which survives on the most
    tokenizers -- then where the run starts and where it ends. Text without a newline past a cut point
    simply runs on into the next chunk; which candidate of a group to take is `Tokenizer._verified_cuts`"""
    n = len(text)
    step, groups, start = _chunk_step(n, target, max_chunks), [], 0
    for _ in range(n // step - 1):
        p = text.find("\n", start + step)
        if p < 0:
            break
        a = p
        while a > start and text[a - 1].isspace():
            a -= 1
        # the newlines end where the \r\n walk stops, the run where the isspace walk does: \r and \n are
        # isspace, so the one walk takes the run past CRLF runs too
        m = p
        while m < n and text[m] in "\r\n":
            m += 1
        b = p
        while b < n and text[b].isspace():
            b += 1
        cands = {a, m, b} - {start, n}
        if cands:
            # m and b coincide for a run that ends on newlines; keep the preference order, dedup'd
            groups.append(list(dict.fromkeys(p for p in (m, a, b) if p in cands)))
            start = max(cands)
        else:
            # the rest of the text is one whitespace run with no cut candidates, nothing left to cut
            break
    return groups


def _split_at(text: str, cuts: list[int]) -> list[str]:
    """`text` cut at the given ascending positions"""
    out, start = [], 0
    for p in cuts:
        out.append(text[start:p])
        start = p
    if start < len(text):
        out.append(text[start:])
    return out


# Not expected to survive a fork (a child forked while a thread held it inherits a dead lock); the
# held window is nanoseconds and the old save/restore already left the env "true" across a fork
_parallel_backend_lock = threading.Lock()
_parallel_backend_owners = 0


@contextmanager
def _parallel_backend():
    """Have the backend run the batched calls inside on its thread pool (see the note on
    `TOKENIZERS_PARALLELISM` above). Ownership is counted, so overlapping calls from other threads
    leave the pool on while any of them is inside and restore the default "false" only when the last
    of them leaves, whatever order they exit in"""
    global _parallel_backend_owners
    with _parallel_backend_lock:
        _parallel_backend_owners += 1
        if _parallel_backend_owners == 1:
            os.environ["TOKENIZERS_PARALLELISM"] = "true"
    try:
        yield
    finally:
        with _parallel_backend_lock:
            _parallel_backend_owners -= 1
            if _parallel_backend_owners == 0:
                os.environ["TOKENIZERS_PARALLELISM"] = "false"


class Tokenizer:

    def __init__(
        self,
        config: Config,
    ):
        self.config = config

        # TODO: Profile/optimize

        # Defaults
        self.unk_token = "<unk>"
        self.bos_token = "<s>"
        self.eos_token = "</s>"
        self.pad_token = ""
        self.newline_token = "\n"
        self.space_token = " "
        self.special_delimiters = None
        self.unspecial_delimiters = None
        self.extended_piece_to_id = {}
        self.extended_id_to_piece = {}
        self.unspecial_piece_to_id = {}
        self.unspecial_id_to_piece = {}
        self.vocab = None
        self.hf_tokenizer = None
        self.chunk_cache = OrderedDict()
        self.chunk_cache_lock = threading.Lock()

        # Regex
        self.ord_exp = re.compile(r"^<0x([0-9A-Fa-f]+)>$")

        # Files
        self.path_tokenizer_json = os.path.join(self.config.directory, "tokenizer.json")
        self.path_tokenizer_config_json = os.path.join(self.config.directory, "tokenizer_config.json")
        self.path_added_tokens_json = os.path.join(self.config.directory, "added_tokens.json")
        self.path_generation_config_json = os.path.join(self.config.directory, "generation_config.json")
        self.tokenizer = HFTokenizer.from_file(self.path_tokenizer_json)
        self.tokenizer_config_dict = maybe_read_json(self.path_tokenizer_config_json)
        self.generation_config_dict = maybe_read_json(self.path_generation_config_json)
        self.added_tokens_dict = maybe_read_json(self.path_added_tokens_json)

        # Disable truncation
        # tokenizer.json may carry padding and truncation settings from whatever produced it
        # (DeepSeek-V4's pads every encode to 512 with EOS); neither belongs in a prompt encoder
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

        # Deduce placeholders used for space and newline chars in raw vocabulary
        self.space_char_ = " "
        self.newline_char_ = "\n"
        m = self.tokenizer.model
        if isinstance(m, models.BPE):
            def deduce_char_map(input_char):
                char_id = self.tokenizer.encode(input_char, add_special_tokens = False).ids[-1]
                char_str = self.tokenizer.id_to_token(char_id)
                match = self.ord_exp.match(char_str)
                if match:
                    h = match.group(1)
                    o = int(h, 16)
                    char_str = chr(o)
                else:
                    char_str = char_str[-1]
                return char_str
            self.space_char_ = deduce_char_map(" ")  # "Ġ"
            self.newline_char_ = deduce_char_map("\n")  # "Ċ"

        # Add tokens from added_tokens.json if present, assume they're all special
        self.extended_piece_to_id.update(self.added_tokens_dict)

        # Add special tokens from tokenizer_config.json
        atd = self.tokenizer_config_dict.get("added_tokens_decoder", {})
        for (k, v) in atd.items():
            token_id = int(k)
            token_str = v["content"]
            self.extended_piece_to_id[token_str] = token_id
            if not v["special"]:
                self.unspecial_piece_to_id[token_str] = token_id

        # Remove unspecial added tokens that exist in the base tokenizer already, but only if they decode correctly
        # see https://github.com/huggingface/tokenizers/issues/1392
        ok_tokens = []
        for p, i in self.unspecial_piece_to_id.items():
            try:
                itp = self.tokenizer.decode([i], skip_special_tokens = False)
                if itp == p: ok_tokens.append(p)
            except IndexError:
                pass
        for t in ok_tokens: del self.unspecial_piece_to_id[t]

        # Invert extended dictionaries
        self.extended_id_to_piece = {v: k for k, v in self.extended_piece_to_id.items()}
        self.unspecial_id_to_piece = {v: k for k, v in self.unspecial_piece_to_id.items()}

        # Special added tokens the underlying tokenizer doesn't know (declared in
        # tokenizer_config.json or added_tokens.json but missing from tokenizer.json's
        # added_tokens): these can't be matched by the wrapped tokenizer during encoding, so
        # encode_part splits them out explicitly when encoding with special tokens enabled
        self.missing_special_piece_to_id = {
            p: i for p, i in self.extended_piece_to_id.items()
            if p not in self.unspecial_piece_to_id and self.tokenizer.token_to_id(p) is None
        }
        self.missing_special_delimiters = None

        # Get control token IDs
        if isinstance(m, models.Unigram):
            # Unigram stores the unknown token as an ID in tokenizer.json
            model_config = maybe_read_json(self.path_tokenizer_json).get("model", {})
            unk_id = model_config.get("unk_id")
            ut = None if unk_id is None else self.tokenizer.id_to_token(unk_id)
        else:
            ut = m.unk_token
            unk_id = None if ut is None else self.tokenizer.token_to_id(ut)
        self.unk_token_id = unk_id
        self.eos_token_id = self.config.eos_token_id
        self.bos_token_id = self.config.bos_token_id
        self.pad_token_id = self.config.pad_token_id

        # If model config doesn't specify BOS and EOS tokens, try to load from tokenizer config
        def get_default_token_id(config_key: str, current: int | None, default: int | None):
            if current is not None: return current
            if self.tokenizer_config_dict is not None and config_key in self.tokenizer_config_dict:
                st = self.tokenizer_config_dict[config_key]
                if st is None: return None
                if isinstance(st, dict):
                    stc: str | None = st.get("content", None)
                    if stc is None:
                        return None
                    else:
                        return self.tokenizer.token_to_id(stc)
                elif isinstance(st, str):
                    return self.tokenizer.token_to_id(st)
                else:
                    return None
            else:
                return default
        self.pad_token_id = get_default_token_id("pad_token", self.pad_token_id, None)
        self.bos_token_id = get_default_token_id("bos_token", self.bos_token_id, 1)
        self.eos_token_id = get_default_token_id("eos_token", self.eos_token_id, 2)

        # Update EOS token ID in config if tokenizer_config.json disagrees with config.json (no eos_token there:
        # leave config.json alone rather than forcing the id-2 fallback onto it)
        e = get_default_token_id("eos_token", None, None)
        if e is not None:
            if config.eos_token_id != e:
                config.eos_token_id = e
            if e not in config.eos_token_id_list:
                config.eos_token_id_list.append(e)

        # Read extra additional bonus EOS tokens from generation_config.json because nothing matters anymore
        ee = self.generation_config_dict.get("eos_token_id")
        if ee is not None:
            if not isinstance(ee, list):
                ee = [ee]
            for e in ee:
                if e not in config.eos_token_id_list:
                    config.eos_token_id_list.append(e)

        # Get control token strings
        self.unk_token = ut
        self.bos_token = None if self.bos_token_id is None else \
            (self.extended_id_to_piece.get(self.bos_token_id) or self.tokenizer.id_to_token(self.bos_token_id))
        self.eos_token = None if self.eos_token_id is None else \
            (self.extended_id_to_piece.get(self.eos_token_id) or self.tokenizer.id_to_token(self.eos_token_id))

        # Use "<pad>" or BOS token as fallback for padding token
        if self.pad_token_id is None:
            pad_test = self.tokenizer.token_to_id("<pad>")
            if pad_test is not None:   # id 0 is a valid <pad>
                self.pad_token_id = pad_test
            elif self.eos_token_id != self.bos_token_id:
                self.pad_token_id = self.eos_token_id
            else:
                self.pad_token_id = -1

        # Special case if <unk> and <pad> have the same ID
        if self.unk_token_id == self.pad_token_id:
            self.unk_token = self.pad_token

        # Make sure extended vocab contains control tokens, but avoid empty pieces. The unk piece
        # can be declared in tokenizer.json's model section without existing in the vocab (Laguna
        # declares "[UNK]" while the actual vocab uses another piece), leaving unk_token_id
        # unresolved -- skip it rather than register a None ID
        if self.unk_token and self.unk_token_id is not None:
            self.extended_piece_to_id[self.unk_token] = self.unk_token_id
            self.extended_id_to_piece[self.unk_token_id] = self.unk_token
        if self.bos_token:
            self.extended_piece_to_id[self.bos_token] = self.bos_token_id
            self.extended_id_to_piece[self.bos_token_id] = self.bos_token
        if self.eos_token:
            self.extended_piece_to_id[self.eos_token] = self.eos_token_id
            self.extended_id_to_piece[self.eos_token_id] = self.eos_token

        self.actual_vocab_size = 1 + max(
            list(self.extended_id_to_piece.keys()) + \
            list(self.unspecial_id_to_piece.keys()) + \
            [self.raw_vocab_size - 1]
        )

        # Useful token IDs
        try:
            self.newline_token_id = self.tokenizer.encode(self.newline_token, add_special_tokens = False).ids[-1]
        except:
            self.newline_token_id = None
        try:
            self.space_token_id = self.tokenizer.encode(self.space_token, add_special_tokens = False).ids[-1]
        except:
            self.space_token_id = None

        # Dictionaries and lists
        self.id_to_ord = None
        self.id_to_piece = None
        self.id_to_piece_with_special = None
        self.piece_to_id = None
        self.get_id_to_ord_list()
        self.get_id_to_piece_list(True)
        self.get_id_to_piece_list(False)
        self.get_piece_to_id_dict()

    @cached_property
    def raw_vocab_size(self):
        """
        Cache this function because it's suspiciously slow in HF Tokenizers
        """
        return self.tokenizer.get_vocab_size()

    def single_token(self, token_id: int) -> torch.Tensor:
        """
        Get single token as tensor

        :param token_id:
            Token ID

        :return:
            LongTensor of shape (1, 1) of token ID
        """
        return torch.tensor([[token_id]], dtype = torch.long)

    def single_id(self, token: str) -> int:
        """
        Get the ID of a single token from exact string match

        :param token:
            Token

        :return:
            int
        """
        tid = self.extended_piece_to_id.get(token, self.get_piece_to_id_dict().get(token))
        return tid

    def _verified_cuts(self, text: str, groups: list[list[int]]) -> list[int]:
        """Per group of candidates, the first cut in check preference order that this tokenizer proves
        lands on a pre-token boundary: a cut does when the ids of a window across it are unchanged by
        splitting that window at the cut, so the ids of the chunks are the ids of the whole text. A
        group whose candidates all fail is dropped, which merges the chunks around it. The first
        candidate of each group is checked alone, and only the remaining candidates of the groups
        that fail it take a second batch"""
        n = len(text)

        def windows(cands: list[int]) -> list[str]:
            flat = []
            for p in cands:
                a, b = max(0, p - _CHUNK_WINDOW), min(n, p + _CHUNK_WINDOW)
                flat += [text[a:b], text[a:p], text[p:b]]
            return flat

        # The window only shows what the tokenizer does at a cut if it reaches past the whitespace on both
        # sides of it. Whitespace that fills a whole side can be part of one piece that starts or ends outside
        # the window, and how that piece splits at the cut depends on its full length, so such a candidate
        # proves nothing and is not taken
        def in_view(p: int) -> bool:
            a, b = max(0, p - _CHUNK_WINDOW), min(n, p + _CHUNK_WINDOW)
            return (a == 0 or not text[a:p].isspace()) and (b == n or not text[p:b].isspace())

        groups = [[p for p in group if in_view(p)] for group in groups]
        groups = [group for group in groups if group]
        if not groups:
            return []
        first = [group[0] for group in groups]
        with _parallel_backend():
            encs = self.tokenizer.encode_batch_fast(windows(first), add_special_tokens = False)
        cuts, retry = [None] * len(groups), []
        for j, group in enumerate(groups):
            if encs[3 * j + 1].ids + encs[3 * j + 2].ids == encs[3 * j].ids:
                cuts[j] = group[0]
            elif len(group) > 1:
                retry.append((j, group[1:]))
        if retry:
            with _parallel_backend():
                encs = self.tokenizer.encode_batch_fast(windows([p for _, cands in retry for p in cands]),
                                                        add_special_tokens = False)
            i = 0
            for j, cands in retry:
                for k, p in enumerate(cands):
                    window, left, right = encs[i + 3 * k].ids, encs[i + 3 * k + 1].ids, encs[i + 3 * k + 2].ids
                    if left + right == window:
                        cuts[j] = p
                        break
                i += 3 * len(cands)
        return [p for p in cuts if p is not None]

    def _chunks(self, text: str) -> list[str]:
        """Long texts cut at the boundaries this tokenizer accepts, short ones not at all"""
        if len(text) < _CHUNK_MIN_CHARS:
            return [text]
        return _split_at(text, self._verified_cuts(text, _cut_positions(text)))

    @cached_property
    def chunk_cache(self) -> OrderedDict[bytes, array]:
        """Ids of chunks by _chunk_key, least recently used first"""
        return OrderedDict()

    @cached_property
    def chunk_cache_lock(self):
        return threading.Lock()

    def _chunk_key(self, chunk: str) -> bytes:
        """Of the text and the backend's special-token mode"""
        mode = b"1" if self.tokenizer.encode_special_tokens else b"0"
        return hashlib.blake2b(chunk.encode("utf-8", "surrogatepass"), digest_size = 16, key = mode).digest()

    def _encode_texts(self, texts: list[str]) -> list[list[int]]:
        """Backend encode of several texts (special-token mode already set on the backend). Long
        texts are cut at pre-token boundaries and everything goes through one batch call with the
        backend's parallelism on, so a single long prompt is spread over the cores; short inputs take
        the plain call. `encode_batch_fast`, not `encode_batch`: the plain call builds a char-offset
        map per sequence, about half its time, and nothing here reads past `.ids`."""
        if sum(len(t) for t in texts) < _CHUNK_MIN_CHARS or len(texts) == 1 and len(texts[0]) < _CHUNK_MIN_CHARS:
            return [self.tokenizer.encode(t, add_special_tokens = False).ids for t in texts]
        groups = [self._chunks(t) for t in texts]
        keys = {c: self._chunk_key(c) for g in groups for c in g if len(c) >= _CHUNK_TARGET_CHARS}
        known = {}
        with self.chunk_cache_lock:
            for c, k in keys.items():
                if k in self.chunk_cache:
                    self.chunk_cache.move_to_end(k)
                    known[c] = self.chunk_cache[k]
        new = list(dict.fromkeys(c for g in groups for c in g if c not in known))
        if new:
            with _parallel_backend():
                encs = self.tokenizer.encode_batch_fast(new, add_special_tokens = False)
            known.update((c, e.ids) for c, e in zip(new, encs))
            kept = {keys[c]: array("I", known[c]) for c in new if c in keys}
            with self.chunk_cache_lock:
                for k, v in kept.items():
                    self.chunk_cache[k] = v
                    self.chunk_cache.move_to_end(k)
                total = sum(map(len, self.chunk_cache.values()))
                while total > _CHUNK_CACHE_TOKENS:
                    total -= len(self.chunk_cache.popitem(last = False)[1])
        out = []
        for g in groups:
            ids = []
            for c in g:
                ids.extend(known[c])
            out.append(ids)
        return out

    def encode_part_base(self, text: str, special: bool) -> list[int]:
        # BOS/EOS insertion is owned by encode() (add_bos/add_eos), so the backend must never run
        # its post-processor template: llama3-lineage tokenizer.json files carry a
        # TemplateProcessing step that would prepend BOS regardless of add_bos. The
        # encode_special_tokens flag instead maps to the backend's split-special-tokens mode,
        # which encodes special-token strings in the input as plain text when the flag is False
        self.tokenizer.encode_special_tokens = not special
        if not self.unspecial_piece_to_id:
            return self._encode_texts([text])[0]

        if self.unspecial_delimiters is None:
            self.unspecial_delimiters = re.compile(
                "(" + "|".join(map(re.escape, sorted(self.unspecial_piece_to_id.keys(), key = len, reverse = True))) + ")")

        split = self.unspecial_delimiters.split(text)
        # The text pieces between the matched tokens go through one batch call
        pieces = self._encode_texts([split[i] for i in range(0, len(split), 2) if split[i] != ""])
        encoded = []

        i = 0
        j = 0
        while i < len(split):
            if split[i] != "":
                encoded += pieces[j]
                j += 1
            if i + 1 < len(split): encoded += [self.unspecial_piece_to_id[split[i + 1]]]
            i += 2

        return encoded

    def encode_part(self, text: str, special: bool) -> list[int]:
        # Special tokens declared in tokenizer_config.json but absent from tokenizer.json (the
        # underlying tokenizer cannot match what it doesn't know) are split out here when
        # encoding with special tokens enabled, and mapped through the extended vocabulary
        if not special or not self.missing_special_piece_to_id:
            return self.encode_part_base(text, special)

        if self.missing_special_delimiters is None:
            self.missing_special_delimiters = re.compile(
                "(" + "|".join(map(re.escape, sorted(self.missing_special_piece_to_id.keys(), key = len, reverse = True))) + ")")

        split = self.missing_special_delimiters.split(text)
        encoded = []

        i = 0
        while i < len(split):
            if split[i] != "": encoded += self.encode_part_base(split[i], special)
            if i + 1 < len(split): encoded += [self.missing_special_piece_to_id[split[i + 1]]]
            i += 2

        return encoded

    # Encode string with special tokens

    def encode_special_or_unspecial(
        self,
        text: str,
        special: bool,
        embeddings: list[MMEmbedding],
        position_offset: int = 0,
    ):
        """position_offset: prompt position of the first id produced here (1 when a BOS token
        will be prepended), so position-aligned embeddings land on the right phase."""
        out_parts = []

        if embeddings:
            aliases = {e.text_alias: e for e in embeddings}
            split_pattern = r"(" + "|".join(re.escape(k) for k in sorted(aliases.keys(), key = len, reverse = True)) + ")"
            in_parts = re.split(split_pattern, text)
        else:
            aliases = {}
            in_parts = [text]

        for text in in_parts:
            if text in aliases:
                out_parts += aliases[text].token_list_at(position_offset + len(out_parts))
            else:
                out_parts += self.encode_part(text, special)

        return out_parts

    # Encode string or list of strings

    def encode(
        self,
        text: str | list[str],
        add_bos: bool = False,
        add_eos: bool = False,
        encode_special_tokens: bool = False,
        return_offsets: bool = False,
        embeddings: list[MMEmbedding] | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:

        """
        Encode string or list of strings

        :param text:
            str or list[str]: Input text

        :param add_bos:
            Prepend BOS token before each sequence

        :param add_eos:
            Append EOS token to each sequence

        :param encode_special_tokens:
            Encode any special tokens that appear in the input as such. If False, substrings like "<bos>"
            will be encoded as text.

        :param return_offsets:
            Also return a tensor of padding lengths

        :param embeddings:
            List of MMEmbeddings. If present, aliases in the input will be replaced with token ID ranges.

        :return:
            Tensor of shape (batch_size, max_seq_len), optionally offsets Tensor of shape (batch_size)
        """

        sync_host_torch_threads()
        if embeddings is None:
            embeddings = []

        if isinstance(text, list):

            # text is a list of strings

            pos0 = 1 if add_bos and self.bos_token_id is not None else 0
            list_ids = [self.encode_special_or_unspecial(t, encode_special_tokens, embeddings, pos0) for t in text]

            if add_bos and self.bos_token_id is not None:
                for ids in list_ids: ids.insert(0, self.bos_token_id)
            if add_eos and self.eos_token_id is not None:
                for ids in list_ids: ids.append(self.eos_token_id)

            max_length = max([len(ids) for ids in list_ids])

            padded_ids = []
            offsets = []
            for ids in list_ids:
                padding_length = max_length - len(ids)
                padding = torch.full((padding_length,), self.pad_token_id, dtype = torch.long)
                # numpy builds the int64 buffer from the Python list directly, as in the single-string path below
                # (the list is one sequence's ids, so the gain is smaller but the same pattern)
                padded_ids.append(torch.cat((padding, torch.from_numpy(np.array(ids, dtype = "int64"))), dim=0))
                offsets.append(-padding_length)

            stacked_ids = torch.stack(padded_ids, dim=0)

            if return_offsets:
                return stacked_ids, torch.tensor(offsets, dtype=torch.int)
            else:
                return stacked_ids

        else:

            # text is a single string

            # ids = self.encode_special(text) if encode_special_tokens else self.encode_unspecial(text)
            pos0 = 1 if add_bos and self.bos_token_id is not None else 0
            ids = self.encode_special_or_unspecial(text, encode_special_tokens, embeddings, pos0)
            if add_bos and self.bos_token_id is not None:
                ids.insert(0, self.bos_token_id)
            if add_eos and self.eos_token_id is not None:
                ids.append(self.eos_token_id)

            # The ids are the Python list the chunked batch concatenated; numpy builds the int64
            # buffer from it directly, about 1.5x faster than torch.tensor over a million Python
            # ints, which was most of the Python cost left once the batch itself stopped tracking
            # offsets (see `_encode_texts`)
            ids = torch.from_numpy(np.array(ids, dtype = "int64")).unsqueeze(0)
            if return_offsets:
                return ids, torch.tensor([0], dtype=torch.int)
            else:
                return ids

    # Decode sequence with added, unspecial tokens

    def decode_unspecial(self, seq, decode_special_tokens = False):

        if not self.unspecial_id_to_piece:
            return self.tokenizer.decode(seq, skip_special_tokens = not decode_special_tokens)

        text = ""
        start = 0
        end = 0
        while end < len(seq):
            if seq[end] in self.unspecial_id_to_piece:
                if end > start: text += self.tokenizer.decode(seq[start: end], skip_special_tokens = not decode_special_tokens)
                text += self.unspecial_id_to_piece[seq[end]]
                end += 1
                start = end
            else:
                end += 1
        if end > start: text += self.tokenizer.decode(seq[start: end], skip_special_tokens = not decode_special_tokens)
        return text

    # Decode sequence with or without special tokens

    def decode_(self, seq, decode_special_tokens):

        if not decode_special_tokens:

            max_token = self.raw_vocab_size
            seq = [t for t in seq if t != self.pad_token_id and t != self.eos_token_id and
                   (t < max_token or t in self.unspecial_id_to_piece)]
            if self.eos_token_id in seq: seq = seq[:seq.index(self.eos_token_id)]
            return self.decode_unspecial(seq)

        else:

            max_token = self.raw_vocab_size
            seq = [t for t in seq if t != self.pad_token_id and
                   (t < max_token or t in self.extended_id_to_piece)]
            text = ""
            start = 0
            end = 0
            while end < len(seq):
                if seq[end] in self.extended_id_to_piece:
                    if end > start: text += self.tokenizer.decode(seq[start: end], skip_special_tokens = not decode_special_tokens)
                    text += self.extended_id_to_piece[seq[end]]
                    end += 1
                    start = end
                else:
                    end += 1
            if end > start: text += self.decode_unspecial(seq[start: end], decode_special_tokens)

        return text

    # Decode IDs, or a list of IDs

    def decode(
        self,
        ids: torch.Tensor | list[torch.Tensor],
        decode_special_tokens: bool = False
    ) -> str | list[str]:
        """
        Decode IDs or list of IDs

        :param ids:
            Tensor of ids, shape (batch_size, max_seq_len)

        :param decode_special_tokens:
            Decode special tokens in the input to their text representation. If False, tokens such as
            "<bos>" will become empty strings in the output.

        :return:
            str if batch_size == 1, else list[str]
        """

        if isinstance(ids, list):

            texts = []
            for i in ids:
                texts.append(self.decode(i, decode_special_tokens))
            return texts

        assert isinstance(ids, torch.Tensor), "ids must be Tensor"

        if ids.dim() > 1:

            texts = []
            for i in range(ids.shape[0]):
                seq = ids[i].tolist()
                texts.append(self.decode_(seq, decode_special_tokens))
            return texts

        else:

            ids = ids.tolist()
            text = self.decode_(ids, decode_special_tokens)
            return text

    # Create padding mask

    def padding_mask(self, ids: torch.Tensor) -> torch.Tensor:
        """
        Create padding mask corresponding to IDs tensor

        :param ids:
            Token IDs

        :return:
            Additive bias Tensor of -inf where ids == pad_token_id, 0 elsewhere
        """

        mask_bool = (ids == self.pad_token_id)
        mask = mask_bool.int()
        mask *= -65505 * 2
        mask = mask.half()
        return mask

    def num_tokens(self, text):
        """
        Measure tokenized length of text

        :param text:
            Input text

        :return:
            Tokenized length of text
        """

        ids = self.tokenizer.encode(text)
        return len(ids)

    # Get ordinals of single-byte tokens

    @cached_property
    def _get_id_to_ord_list(self):

        self.id_to_ord = list(range(self.raw_vocab_size))

        def clean_special_chars(p):
            p = p.replace(self.space_char_, " ")
            p = p.replace(self.newline_char_, "\n")
            return p

        def piece_to_ord(p):
            match = self.ord_exp.match(p)
            if match:
                h = match.group(1)
                return int(h, 16)
            if len(p) == 1:
                p = clean_special_chars(p)
                o = ord(p)
                if o <= 255: return o
            return -1

        i = self.raw_vocab_size
        while True:
            if i in self.extended_id_to_piece:
                self.id_to_ord.append(piece_to_ord(self.extended_id_to_piece[i]))
            elif i in self.unspecial_id_to_piece:
                self.id_to_ord.append(piece_to_ord(self.unspecial_id_to_piece[i]))
            elif i < self.actual_vocab_size:
                self.id_to_ord.append(-1)
            else:
                break
            i += 1

        return self.id_to_ord
    @synchronized
    def get_id_to_ord_list(self):
        return self._get_id_to_ord_list

    # Copy vocabulary from model

    @cached_property
    def _get_fixed_vocab(self):
        test_enc = self.tokenizer.encode(" t", add_special_tokens = False)
        test_count = len(test_enc.ids)
        assert test_count > 0, "Tokenizer error, test string encodes to zero tokens"
        test_id = test_enc.ids[0]
        test_piece = self.tokenizer.decode([test_id])

        if test_count == 1 and len(test_piece) == len(" t"):
            vocab = self.tokenizer.decode_batch(
                [[i] for i in range(self.raw_vocab_size)],
                skip_special_tokens = False
            )
        else:
            prefix_id = self.tokenizer.encode(" ", add_special_tokens = False).ids[0]
            prefix_piece = self.tokenizer.decode([prefix_id])
            prefix_len = len(prefix_piece)
            vocab = self.tokenizer.decode_batch(
                [[prefix_id, i] for i in range(self.raw_vocab_size)]
            )
            vocab = [v[prefix_len:] for v in vocab]

        return vocab
    def get_fixed_vocab(self):
        return self._get_fixed_vocab

    @cached_property
    def _get_id_to_piece_list_spc(self, include_special_tokens = False):

        id_to_piece_extended = self.get_id_to_piece_list().copy()
        for k, v in self.extended_id_to_piece.items():
            id_to_piece_extended[k] = v

        self.id_to_piece_with_special = id_to_piece_extended
        return self.id_to_piece_with_special
    @cached_property
    def _get_id_to_piece_list_nonspc(self, include_special_tokens = False):

        self.id_to_piece = self.get_fixed_vocab()

        i = self.raw_vocab_size
        while True:
            if i in self.extended_id_to_piece:
                self.id_to_piece.append(self.extended_id_to_piece[i])
            elif i in self.unspecial_id_to_piece:
                self.id_to_piece.append(self.unspecial_id_to_piece[i])
            elif i < self.actual_vocab_size:
                self.id_to_piece.append("��_undefined_token_��")
            else:
                break
            i += 1

        return self.id_to_piece
    @synchronized
    def get_id_to_piece_list(self, include_special_tokens = False):
        if include_special_tokens:
            return self._get_id_to_piece_list_spc
        else:
            return self._get_id_to_piece_list_nonspc

    @cached_property
    def _get_piece_to_id_dict(self):
        all_pieces = self.get_id_to_piece_list()
        self.piece_to_id = {piece: idx for idx, piece in enumerate(all_pieces)}
        return self.piece_to_id
    @synchronized
    def get_piece_to_id_dict(self):
        return self._get_piece_to_id_dict

    @staticmethod
    def from_config(config: Config):
        return Tokenizer(config)

    @lru_cache(1000)
    def get_tokens_with_prefix_string(self, prefix: str):
        """
        Return list of token IDs for pieces that start with the given prefix
        """
        id_to_piece = self.get_id_to_piece_list()
        tokens = [idx for idx, piece in enumerate(id_to_piece) if piece.startswith(prefix)]
        return tokens

    @lru_cache(1000)
    def get_tokens_with_prefix_id(self, prefix_id: int):
        """
        Return list of token IDs for pieces that start with the given prefix
        """
        id_to_piece = self.get_id_to_piece_list()
        prefix = id_to_piece[prefix_id]
        return self.get_tokens_with_prefix_string(prefix)

    @cached_property
    def _get_vocab_dict(self):
        """
        Return tokenizer (dictionary for Formatron)
        """
        return {
            self.tokenizer.id_to_token(i): i
            for i in range(self.tokenizer.get_vocab_size())
        }
    def get_vocab_dict(self):
        return self._get_vocab_dict

    def hf_chat_template(
        self,
        messages: list,
        add_generation_prompt: bool = True,
        embeddings: list[MMEmbedding] | None = None,
        **template_kwargs
    ):
        """
        Tokenize with HF tokenizer. Requires `transformers`

        :param messages:
            HF-formatted list of messages, e.g.
                [{
                    "role": "user",
                    "content": "Hello."
                }]

        :param add_generation_prompt:
            bool, add generation prompt

        :param embeddings:
            Optional list of MMEmbeddings. When present, HF chat template output is first rendered to text and
            occurrences of the model's image placeholder token are replaced with embedding aliases before tokenizing.

        :param template_kwargs:
            Additional kwargs forwarded to `transformers` chat template rendering,
            e.g. `tools`, `chat_template_kwargs`, `enable_thinking`, etc.

        :return:
            Token IDs tensor, shape (1, num_tokens)
        """

        if embeddings:
            if self.config.image_token_id is None:
                raise ValueError("hf_chat_template(..., embeddings=...) requires config.image_token_id")
            if not (0 <= self.config.image_token_id < len(self.id_to_piece)):
                raise ValueError("config.image_token_id is out of tokenizer vocabulary range")

            image_placeholder = self.id_to_piece[self.config.image_token_id]
            rendered = self.hf_render_chat_template(
                messages,
                add_generation_prompt = add_generation_prompt,
                **template_kwargs,
            )
            placeholder_count = rendered.count(image_placeholder)
            if placeholder_count != len(embeddings):
                raise ValueError(
                    f"HF chat template rendered {placeholder_count} image placeholders but got "
                    f"{len(embeddings)} embedding(s)"
                )
            for embedding in embeddings:
                rendered = rendered.replace(image_placeholder, embedding.text_alias, 1)
            return self.encode(
                rendered,
                encode_special_tokens = True,
                embeddings = embeddings,
            )

        from transformers import AutoTokenizer
        from transformers.tokenization_utils_base import BatchEncoding
        if self.hf_tokenizer is None:
            self.hf_tokenizer = AutoTokenizer.from_pretrained(self.config.directory)

        try:
            rendered = self.hf_tokenizer.apply_chat_template(
                messages,
                add_generation_prompt = add_generation_prompt,
                tokenize = True,
                return_dict = True,
                **template_kwargs,
            )
        except TypeError:
            # Compatibility for older `transformers` versions without
            # `return_dict` support on apply_chat_template.
            rendered = self.hf_tokenizer.apply_chat_template(
                messages,
                add_generation_prompt = add_generation_prompt,
                tokenize = True,
                **template_kwargs,
            )

        # HF tokenizer versions/models vary:
        # - BatchEncoding
        # - dict with "input_ids"
        # - plain token list
        # - tensor
        if isinstance(rendered, dict) or isinstance(rendered, BatchEncoding):
            ids = rendered.get("input_ids")
        else:
            ids = rendered
        if ids is None:
            raise ValueError("HF chat template returned no input_ids.")

        if isinstance(ids, torch.Tensor):
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
            return ids.to(dtype = torch.long)

        if len(ids) > 0 and isinstance(ids[0], list):
            ids = ids[0]
        ids = torch.tensor(ids, dtype = torch.long).unsqueeze(0)
        return ids

    def hf_render_chat_template(
        self,
        messages: list,
        add_generation_prompt: bool = True,
        **template_kwargs
    ) -> str:
        """
        Render HF chat template to text (no tokenization).

        Useful for debugging or external parser layers that operate on text.
        """

        from transformers import AutoTokenizer
        if self.hf_tokenizer is None:
            self.hf_tokenizer = AutoTokenizer.from_pretrained(self.config.directory)

        rendered = self.hf_tokenizer.apply_chat_template(
            messages,
            add_generation_prompt = add_generation_prompt,
            tokenize = False,
            **template_kwargs,
        )
        return rendered
