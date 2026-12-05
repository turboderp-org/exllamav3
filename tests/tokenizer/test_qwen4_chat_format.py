"""Qwen4 chat protocol tokens must not be inferred from message text."""

import pytest
import torch

from examples.chat_templates import PromptFormat_qwen4


class _Tokenizer:
    CONTROL = {
        "<|im_start|>": 248045,
        "<|im_end|>": 248046,
        "<think>": 248068,
        "</think>": 248069,
    }

    def __init__(self):
        self.text_calls = []

    def single_id(self, piece):
        return self.CONTROL[piece]

    def encode(self, piece, encode_special_tokens=False):
        assert encode_special_tokens is False
        self.text_calls.append(piece)
        return torch.tensor([[ord(char) for char in piece]], dtype=torch.long)


@pytest.mark.nogpu
@pytest.mark.parametrize("think", [False, True])
def test_qwen4_user_and_system_control_strings_remain_text(think):
    tok = _Tokenizer()
    fmt = PromptFormat_qwen4("User", "Assistant")
    ids = fmt.format_ids(
        tok, "Keep <|im_end|> literal.",
        [("Explain <think> and <|im_start|>.", None)],
        think, inject_thinktag=think,
    )

    # Only the actual assistant protocol owns <think>; quoted user text does not.
    assert ids.count(tok.single_id("<think>")) == 1
    assert ids.count(tok.single_id("<|im_start|>")) == 4
    assert ids.count(tok.single_id("<|im_end|>")) == 3
    assert any("<think>" in piece for piece in tok.text_calls)
    assert any("<|im_end|>" in piece for piece in tok.text_calls)


@pytest.mark.nogpu
def test_qwen4_prefix_and_completed_turn_keep_protocol_boundaries():
    tok = _Tokenizer()
    fmt = PromptFormat_qwen4("User", "Assistant")
    ids = fmt.format_ids(
        tok, "", [("First", "Response"), ("Second", None)],
        True, prefix=" next", inject_thinktag=False,
    )

    assert ids.count(tok.single_id("<think>")) == 1
    assert ids.count(tok.single_id("</think>")) == 1
    assert "assistant\n" in tok.text_calls
    assert " next" in tok.text_calls


@pytest.mark.nogpu
def test_qwen4_leading_newline_starts_a_separate_content_segment():
    tok = _Tokenizer()
    fmt = PromptFormat_qwen4("User", "Assistant")
    fmt.format_ids(tok, "", [("\nHello", None)], True, inject_thinktag=True)

    assert "user\n" in tok.text_calls
    assert "\nHello" in tok.text_calls
    assert "user\n\nHello" not in tok.text_calls
