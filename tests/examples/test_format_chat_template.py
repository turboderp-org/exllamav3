"""Test the prompt inspection CLI without downloading a tokenizer."""

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.nogpu, pytest.mark.hf]


@pytest.mark.parametrize("omit_system", [False, True])
def test_chat_template_system_message_option(tmp_path, omit_system):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    model = Tokenizer(WordLevel(
        {"[UNK]": 0, "SYSTEM_MESSAGE_HERE": 1, "USER_MESSAGE_HERE": 2},
        unk_token = "[UNK]",
    ))
    model.pre_tokenizer = WhitespaceSplit()
    template = "{% for message in messages %}{{ message.content }} {% endfor %}"
    if omit_system:
        template = (
            "{% if messages[0].role != 'user' %}{{ raise_exception('Requires user first') }}{% endif %}"
            + template
        )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = model,
        unk_token = "[UNK]",
        chat_template = template,
    )
    tokenizer.save_pretrained(tmp_path)

    tool = Path(__file__).resolve().parents[2] / "util/format_chat_template.py"
    args = [sys.executable, str(tool), str(tmp_path)]
    if omit_system:
        args.append("--no-system")
    result = subprocess.run(args, capture_output = True, text = True, check = True)
    assert "USER_MESSAGE_HERE" in result.stdout
    assert (": 'SYSTEM_MESSAGE_HERE'" in result.stdout) == (not omit_system)
    assert ": 'USER_MESSAGE_HERE'" in result.stdout
