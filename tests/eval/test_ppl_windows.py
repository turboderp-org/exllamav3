from types import SimpleNamespace

import pytest
import torch

from testlib.repo_scripts import load_repo_script

pytestmark = pytest.mark.nogpu


@pytest.mark.parametrize("num_tokens, stride, expected", [
    (4, 4, [[0, 1, 2, 3]]),
    (7, 4, [[0, 1, 2, 3]]),
    (8, 4, [[0, 1, 2, 3], [4, 5, 6, 7]]),
    (9, 4, [[0, 1, 2, 3], [4, 5, 6, 7]]),
    (5, 2, [[0, 1, 2, 3]]),
    (6, 2, [[0, 1, 2, 3], [2, 3, 4, 5]]),
])
def test_get_test_tokens_keeps_every_complete_window(monkeypatch, num_tokens, stride, expected):
    pytest.importorskip("datasets")
    ppl = load_repo_script("eval/ppl.py")
    monkeypatch.setattr(ppl, "get_dataset_text", lambda spec: "wiki2")
    tokenizer = SimpleNamespace(encode = lambda text: torch.arange(num_tokens).unsqueeze(0))

    assert ppl.get_test_tokens(tokenizer, 3, eval_len = 4, eval_stride = stride).tolist() == expected
    assert ppl.get_test_tokens(tokenizer, 1, eval_len = 4, eval_stride = stride).tolist() == expected[:1]
