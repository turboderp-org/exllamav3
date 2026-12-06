from types import SimpleNamespace

import pytest
import torch

from testlib.repo_scripts import load_repo_script

pytestmark = pytest.mark.nogpu


def test_spec_decode_throughput_uses_total_generation_time(monkeypatch):
    pytest.importorskip("tabulate")
    spec_decode = load_repo_script("eval/spec_decode.py")
    monkeypatch.setattr(spec_decode, "prompt_files", [
        ("Category", "trivial.json", False),
        ("Category", "trivial.json", False),
    ])

    class Generator:
        model = SimpleNamespace(config = SimpleNamespace(eos_token_id_list = []))

        def __init__(self):
            self.stats = iter([(8, 1.0), (12, 3.0)])

        def enqueue(self, job):
            self.pending = True

        def num_remaining_jobs(self):
            return self.pending

        def iterate(self):
            self.pending = False
            tokens, seconds = next(self.stats)
            return [{
                "stage": "streaming", "eos": True, "new_tokens": tokens, "time_generate": seconds,
                "accepted_draft_tokens": 2, "rejected_draft_tokens": 1,
            }]

    tokenizer = SimpleNamespace(hf_chat_template = lambda **kwargs: torch.tensor([[1, 2]]))
    measure = spec_decode.measure(Generator(), tokenizer, None, 16)["Category"]
    assert measure["tps"] == pytest.approx(5.0)
    assert measure["acc_len"] == pytest.approx(4 / 16)
    assert measure["draft_len"] == pytest.approx(6 / 16)
