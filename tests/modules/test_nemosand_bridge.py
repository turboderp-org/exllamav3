import numpy as np
import pytest
import torch
from tokenizers import AddedToken, Tokenizer
from tokenizers import models, processors

from exllamav3.modules import NGramEmbedding
from exllamav3.modules.nemosand import NemoSandBridge
from exllamav3.util.nemosand_manifest import NemoSandManifest

pytestmark = pytest.mark.nogpu

CHAR_BASE = 100
DONOR_BOS_ID = 46
DONOR_EOS_ID = 47
DONOR_UD_ID = 48
DONOR_REPL_ID = 70
DONOR_ZH_ID = 71

ID = {
    "a": 1001,
    "b": 1002,
    "c": 1003,
    "d": 1004,
    "e": 1005,
    "f": 1006,
    "g": 1007,
    "h": 1008,
    "empty": 1009,
    "zh1": 1010,
    "zh2": 1011,
    "zh3a": 1012,
    "zh3b": 1013,
    "zh3c": 1014,
    "e4": 1015,
    "lt": 1016,
    "ud": 1017,
    "gt": 1018,
    "s": 1019,
}

PIECES = {
    ID["a"]: b"a",
    ID["b"]: b"b",
    ID["c"]: b"c",
    ID["d"]: b"d",
    ID["e"]: b"e",
    ID["f"]: b"f",
    ID["g"]: b"g",
    ID["h"]: b"h",
    ID["empty"]: b"",
    ID["zh1"]: b"\xe4\xb8",
    ID["zh2"]: b"\xad",
    ID["zh3a"]: b"\xe4",
    ID["zh3b"]: b"\xb8",
    ID["zh3c"]: b"\xad",
    ID["e4"]: b"\xe4",
    ID["lt"]: b"<",
    ID["ud"]: b"<|ud|>",
    ID["gt"]: b">",
    ID["s"]: b"s",
}

# canonical layer-1 n-gram hash parameters from the pinned donor metadata
CANONICAL_HEAD_SIZES = [
    16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
    16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
    16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
]
CANONICAL_HEAD_OFFSETS = [
    0, 16000057, 32000136, 48000217, 64000314, 80000435, 96000564, 112000697,
    128000880, 144001069, 160001276, 176001487, 192001740, 208002017, 224002306, 240002613,
    256002934, 272003273, 288003654, 304004047, 320004446, 336004849, 352005258, 368005705,
]
CANONICAL_MULTIPLIERS = [76632096046245, 4839876093313, 35959672319349, 73987337458391]


def _bytes_to_unicode() -> dict[int, str]:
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


_BYTE_CHARS = _bytes_to_unicode()


def _gpt2_chars(data: bytes) -> str:
    return "".join(_BYTE_CHARS[b] for b in data)


class FakeRecipient:

    def __init__(self, pieces: dict[int, bytes]):
        self.pieces = pieces

    def id_to_token(self, token_id: int):
        piece = self.pieces.get(token_id)
        return None if piece is None else _gpt2_chars(piece)


def donor_char_id(ch: str) -> int:
    return CHAR_BASE + ord(ch)


def mapped_char(ch: str) -> int:
    return 1000 + ord(ch)


def make_token_map(overrides: dict[int, int] | None = None) -> np.ndarray:
    arr = np.zeros(NemoSandManifest.TOKEN_MAP_SIZE, dtype = np.int64)
    arr[NemoSandManifest.PAD_TOKEN_ID] = NemoSandManifest.PAD_MAPPED_ID
    for code in range(32, 127):
        arr[CHAR_BASE + code] = 1000 + code
    arr[DONOR_BOS_ID] = 4600
    arr[DONOR_EOS_ID] = 4700
    arr[DONOR_UD_ID] = 5002
    arr[DONOR_REPL_ID] = 5000
    arr[DONOR_ZH_ID] = 5001
    if overrides:
        for key, value in overrides.items():
            arr[key] = value
    return arr


def make_donor_path(tmp_path, name: str = "donor") -> str:
    vocab = {
        "<unk>": 0,
        "<pad>": 2,
        "<s>": DONOR_BOS_ID,
        "</s>": DONOR_EOS_ID,
        "<|ud|>": DONOR_UD_ID,
        "\ufffd": DONOR_REPL_ID,
        "中": DONOR_ZH_ID,
    }
    for code in range(32, 127):
        vocab[chr(code)] = CHAR_BASE + code
    tokenizer = Tokenizer(models.BPE(vocab = vocab, merges = []))
    tokenizer.add_special_tokens([
        AddedToken("<pad>", special = True),
        AddedToken("<s>", special = True),
        AddedToken("</s>", special = True),
    ])
    tokenizer.add_tokens([AddedToken("<|ud|>", special = False, normalized = False)])
    tokenizer.post_processor = processors.TemplateProcessing(
        single = "<s> $A", special_tokens = [("<s>", DONOR_BOS_ID)])
    # bridge must disable both settings from the donor tokenizer.json
    tokenizer.enable_truncation(max_length = 2)
    tokenizer.enable_padding(pad_id = 2, pad_token = "<pad>")
    path = tmp_path / f"{name}.json"
    tokenizer.save(str(path))
    return str(path)


def make_bridge(tmp_path, overrides: dict[int, int] | None = None, name: str = "donor") -> NemoSandBridge:
    return NemoSandBridge(
        FakeRecipient(PIECES),
        make_donor_path(tmp_path, name),
        make_token_map(overrides),
    )


def _empty_prev() -> torch.Tensor:
    return torch.full((1, 7), -1, dtype = torch.int64)


def _run(bridge: NemoSandBridge, inp: list[int], prev: list[int] | None = None):
    prev_ids = torch.tensor([prev if prev is not None else [-1] * 7], dtype = torch.int64)
    input_ids = torch.tensor([inp], dtype = torch.int64)
    windows, keep = bridge.build_windows(prev_ids, input_ids)
    return windows.tolist(), keep.tolist()


def test_control_boundaries_and_keep_mask(tmp_path):
    bridge = make_bridge(tmp_path)

    windows, keep = _run(bridge, [ID["a"]], prev = [-1] * 7)
    assert windows == [[2, 2, 2, mapped_char("a")]]
    assert keep == [[1.0]]

    # the latest control token trims the suffix; older history and controls are ignored
    windows, keep = _run(
        bridge,
        [ID["f"]],
        prev = [10, ID["a"], ID["b"], ID["c"], ID["d"], 999, ID["e"]],
    )
    assert windows == [[2, 2, mapped_char("e"), mapped_char("f")]]
    assert keep == [[1.0]]

    # a control token at the end of prev leaves only the current token in the suffix
    windows, keep = _run(
        bridge,
        [ID["h"]],
        prev = [ID["a"], ID["b"], ID["c"], ID["d"], ID["e"], ID["f"], 10],
    )
    assert windows == [[2, 2, 2, mapped_char("h")]]
    assert keep == [[1.0]]

    # a control token at the start of an eight-token window is a boundary; seven tokens follow it
    windows, keep = _run(
        bridge,
        [ID["g"]],
        prev = [10, ID["a"], ID["b"], ID["c"], ID["d"], ID["e"], ID["f"]],
    )
    assert windows == [[
        mapped_char("d"), mapped_char("e"), mapped_char("f"), mapped_char("g")
    ]]
    assert keep == [[1.0]]

    # current control tokens keep mask 0; a normal token with an empty byte piece keeps mask 1
    for control in (999, -1):
        windows, keep = _run(
            bridge,
            [control],
            prev = [ID["a"], ID["b"], ID["c"], ID["d"], ID["e"], ID["f"], ID["g"]],
        )
        assert windows == [[2, 2, 2, 2]]
        assert keep == [[0.0]]

    windows, keep = _run(bridge, [ID["empty"], ID["a"], 10, ID["b"]])
    assert windows == [
        [2, 2, 2, 2],
        [2, 2, 2, mapped_char("a")],
        [2, 2, 2, 2],
        [2, 2, 2, mapped_char("b")],
    ]
    assert keep == [[1.0, 1.0, 0.0, 1.0]]


def test_raw_piece_concatenation_and_malformed_utf8(tmp_path):
    bridge = make_bridge(tmp_path)
    repl = make_token_map()[DONOR_REPL_ID]
    zh = make_token_map()[DONOR_ZH_ID]

    windows, keep = _run(bridge, [ID["zh1"], ID["zh2"]])
    assert windows == [
        [2, 2, repl, repl],
        [2, 2, 2, zh],
    ]
    assert keep == [[1.0, 1.0]]

    windows, keep = _run(bridge, [ID["zh3a"], ID["zh3b"], ID["zh3c"]])
    assert windows == [
        [2, 2, 2, repl],
        [2, 2, repl, repl],
        [2, 2, 2, zh],
    ]
    assert keep == [[1.0, 1.0, 1.0]]

    # interrupted sequence: E4 is invalid against the following ASCII byte, then 'a' decodes
    windows, keep = _run(bridge, [ID["e4"], ID["a"]])
    assert windows == [
        [2, 2, 2, repl],
        [2, 2, repl, mapped_char("a")],
    ]
    assert keep == [[1.0, 1.0]]

    # raw bytes concatenate across recipient tokens before UTF-8 recovery and donor tokenization
    windows, keep = _run(bridge, [ID["a"], ID["zh1"], ID["zh2"]])
    assert windows == [
        [2, 2, 2, mapped_char("a")],
        [2, mapped_char("a"), repl, repl],
        [2, 2, mapped_char("a"), zh],
    ]
    assert keep == [[1.0, 1.0, 1.0]]


def test_window_over_donor_token_cap_is_empty(tmp_path):
    long_id = 1020
    # llama.cpp reports a negative token count past its 256-token buffer and the reference treats that as an
    # empty window, not a window built from the last four tokens of a longer suffix
    bridge = NemoSandBridge(
        FakeRecipient({**PIECES, long_id: b"a" * 257}),
        make_donor_path(tmp_path, "cap"),
        make_token_map(),
    )
    windows, keep = _run(bridge, [long_id])
    assert windows == [[2, 2, 2, 2]]
    assert keep == [[1.0]]

    at_cap = NemoSandBridge(
        FakeRecipient({**PIECES, long_id: b"a" * 256}),
        make_donor_path(tmp_path, "cap256"),
        make_token_map(),
    )
    windows, _ = _run(at_cap, [long_id])
    assert windows == [[mapped_char("a")] * 4]


def test_user_defined_tokens_and_no_automatic_bos_eos(tmp_path):
    donor_path = make_donor_path(tmp_path, "flags")
    raw = Tokenizer.from_file(donor_path)
    raw.no_truncation()
    raw.no_padding()
    assert raw.encode("a", add_special_tokens = True).ids[0] == DONOR_BOS_ID
    raw.encode_special_tokens = False
    assert raw.encode("a<s>b", add_special_tokens = False).ids == [
        donor_char_id("a"), DONOR_BOS_ID, donor_char_id("b")
    ]
    assert raw.encode("a<|ud|>b", add_special_tokens = False).ids == [
        donor_char_id("a"), DONOR_UD_ID, donor_char_id("b")
    ]

    bridge = make_bridge(tmp_path, name = "flags_bridge")
    windows, keep = _run(
        bridge,
        [ID["a"], ID["lt"], ID["s"], ID["gt"], ID["b"]],
    )
    assert windows == [
        [2, 2, 2, mapped_char("a")],
        [2, 2, mapped_char("a"), mapped_char("<")],
        [2, mapped_char("a"), mapped_char("<"), mapped_char("s")],
        [mapped_char("a"), mapped_char("<"), mapped_char("s"), mapped_char(">")],
        [mapped_char("<"), mapped_char("s"), mapped_char(">"), mapped_char("b")],
    ]
    assert keep == [[1.0] * 5]
    assert all(0 not in row and 4600 not in row and 4700 not in row for row in windows)

    windows, keep = _run(bridge, [ID["a"], ID["ud"], ID["b"]])
    assert windows == [
        [2, 2, 2, mapped_char("a")],
        [2, 2, mapped_char("a"), 5002],
        [2, mapped_char("a"), 5002, mapped_char("b")],
    ]
    assert keep == [[1.0, 1.0, 1.0]]


def test_chunking_replay_and_batch_independence(tmp_path):
    bridge = make_bridge(tmp_path)
    seq = [
        ID["a"], ID["b"], ID["c"], ID["d"], ID["e"], ID["f"], ID["g"], ID["h"],
        ID["zh1"], ID["zh2"], ID["lt"], ID["s"], ID["gt"], ID["b"], ID["empty"], ID["a"],
    ]
    prev = _empty_prev()
    full_windows, full_keep = bridge.build_windows(
        prev, torch.tensor([seq], dtype = torch.int64))

    for chunks in ([1] * len(seq), [3, 1, 4, 2, 6], [len(seq)]):
        cur_prev = prev.clone()
        windows_parts = []
        keep_parts = []
        offset = 0
        for size in chunks:
            inp = torch.tensor([seq[offset:offset + size]], dtype = torch.int64)
            windows, keep = bridge.build_windows(cur_prev, inp)
            windows_parts.append(windows)
            keep_parts.append(keep)
            cur_prev = torch.cat([cur_prev, inp], dim = 1)[:, -7:]
            offset += size
        assert offset == len(seq)
        assert torch.equal(torch.cat(windows_parts, dim = 0), full_windows)
        assert torch.equal(torch.cat(keep_parts, dim = 1), full_keep)

    replay_windows, replay_keep = bridge.build_windows(
        prev, torch.tensor([seq], dtype = torch.int64))
    assert torch.equal(replay_windows, full_windows)
    assert torch.equal(replay_keep, full_keep)

    batch_prev = torch.tensor([
        [10, ID["a"], ID["b"], ID["c"], ID["d"], ID["e"], ID["f"]],
        [ID["a"], ID["b"], ID["c"], ID["d"], ID["e"], ID["f"], -1],
    ], dtype = torch.int64)
    batch_input = torch.tensor([
        [ID["g"], ID["h"], ID["a"], ID["b"], ID["c"], ID["d"], ID["e"], ID["f"],
         ID["g"], ID["h"], ID["empty"], ID["a"]],
        [ID["g"], ID["h"], ID["a"], ID["b"], 999, ID["d"], ID["e"], ID["f"],
         ID["g"], ID["h"], ID["lt"], ID["s"]],
    ], dtype = torch.int64)
    batch_windows, batch_keep = bridge.build_windows(batch_prev, batch_input)
    assert batch_windows.shape == (24, 4)
    assert batch_keep.shape == (2, 12)
    for row in range(2):
        windows, keep = bridge.build_windows(batch_prev[row:row + 1], batch_input[row:row + 1])
        assert torch.equal(batch_windows[row * 12:(row + 1) * 12], windows)
        assert torch.equal(batch_keep[row:row + 1], keep)


def test_mapping_validation_dead_and_out_of_range_ids(tmp_path):
    donor_path = make_donor_path(tmp_path, "map")
    recipient = FakeRecipient(PIECES)
    good = make_token_map()
    with pytest.raises(ValueError):
        NemoSandBridge(recipient, donor_path, good[:-1])
    bad_value = good.copy()
    bad_value[donor_char_id("a")] = -2
    with pytest.raises(ValueError):
        NemoSandBridge(recipient, donor_path, bad_value)
    bad_pad = good.copy()
    bad_pad[NemoSandManifest.PAD_TOKEN_ID] = 3
    with pytest.raises(ValueError):
        NemoSandBridge(recipient, donor_path, bad_pad)

    bridge = make_bridge(tmp_path, overrides = {donor_char_id("b"): -1})
    windows, keep = _run(bridge, [ID["a"], ID["b"], ID["c"], ID["d"]])
    assert windows[-1] == [2, 2, mapped_char("c"), mapped_char("d")]
    assert keep == [[1.0, 1.0, 1.0, 1.0]]

    bridge = make_bridge(tmp_path, overrides = {donor_char_id("a"): -1}, name = "dead_oldest")
    windows, keep = _run(bridge, [ID["a"], ID["b"], ID["c"], ID["d"], ID["e"]])
    assert windows[-1] == [
        mapped_char("b"), mapped_char("c"), mapped_char("d"), mapped_char("e")
    ]
    assert keep == [[1.0] * 5]

    out_vocab = {"a": NemoSandManifest.TOKEN_MAP_SIZE}
    out_tokenizer = Tokenizer(models.BPE(vocab = out_vocab, merges = []))
    out_path = tmp_path / "out_of_range.json"
    out_tokenizer.save(str(out_path))
    out_bridge = NemoSandBridge(recipient, str(out_path), good)
    windows, keep = _run(out_bridge, [ID["a"]])
    assert windows == [[2, 2, 2, 2]]
    assert keep == [[1.0]]


def _reference_hash(window: list[int]) -> list[int]:
    mask = (1 << 64) - 1
    rolling = (window[3] * CANONICAL_MULTIPLIERS[0]) & mask
    rows = []
    for order in range(1, 4):
        rolling = (
            rolling ^ ((window[3 - order] * CANONICAL_MULTIPLIERS[order]) & mask)
        ) & mask
        for head in range(8):
            col = (order - 1) * 8 + head
            rows.append(
                rolling % CANONICAL_HEAD_SIZES[col] + CANONICAL_HEAD_OFFSETS[col]
            )
    return rows


def test_hash_goldens_with_canonical_parameters(tmp_path):
    overrides = {
        donor_char_id("a"): 11,
        donor_char_id("b"): 2,
        donor_char_id("c"): 13,
        donor_char_id("d"): 14,
        donor_char_id("e"): 99091,
    }
    bridge = make_bridge(tmp_path, overrides = overrides, name = "hash")
    inp = torch.tensor([
        [ID["empty"], ID["a"], ID["b"], ID["c"], ID["d"], ID["e"]]
    ], dtype = torch.int64)
    windows, keep = bridge.build_windows(_empty_prev(), inp)
    expected_windows = [
        [2, 2, 2, 2],
        [2, 2, 2, 11],
        [2, 2, 11, 2],
        [2, 11, 2, 13],
        [11, 2, 13, 14],
        [2, 13, 14, 99091],
    ]
    assert windows.tolist() == expected_windows
    assert keep.tolist() == [[1.0] * 6]

    module = NGramEmbedding(
        config = None,
        key = "nemosand_hash_golden",
        ngram_size = 4,
        heads_per_ngram = 8,
        ple_embed_dim = 24 * 256,
        eos_token_id = NemoSandManifest.PAD_TOKEN_ID,
        segment = False,
    )
    module.head_vocab_sizes = torch.tensor(CANONICAL_HEAD_SIZES, dtype = torch.int64)
    module.layer_multipliers = torch.tensor(CANONICAL_MULTIPLIERS, dtype = torch.int64)
    module.head_offsets = torch.tensor(CANONICAL_HEAD_OFFSETS, dtype = torch.int64)
    got = module.compute_ngram_ids(windows, 1).reshape(len(expected_windows), 24).tolist()
    expected = [_reference_hash(row) for row in expected_windows]
    assert got == expected
