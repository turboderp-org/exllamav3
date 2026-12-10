"""
CPU-only integration test for sc_trace's checkpoint/resume loop, with a fake generator.

No model, no GPU: model_init.init / Generator / Job / Tokenizer are fakes, CONVERSATIONS is
shrunk to two two-turn conversations, and the fake generator emits a fixed deterministic
response per job. A fresh run of target 36 tokens is exactly one epoch (2 convs x 2 turns x
(5-or-7 input + 3 output) tokens = 24 in + 12 out). The test then simulates a mid-run kill
(checkpoint on disk, final outputs removed) and checks that a rerun resumes: completed waves
are skipped (the generator receives no jobs for them), restored rows are byte-identical, a
higher target continues into the next epoch with a clean per-epoch context, and the
checkpoint is removed only once the final outputs are written.
"""

import json
import os
import types

import pytest
import torch

import sc_trace

pytestmark = [pytest.mark.nogpu]


class FakeTokenizer:
    actual_vocab_size = 1000

    def hf_chat_template(self, messages, add_generation_prompt = True, **vars):
        ids = [1, 2, 3]
        for m in messages:
            ids.append(10 + (len(m["content"]) % 50))
        if add_generation_prompt:
            ids.append(99)
        return torch.tensor([ids])  # the real tokenizer returns shape (1, num_tokens)

    def decode(self, ids, decode_special_tokens = True):
        return "resp"


class FakeGenerator:
    """Each iterate() call fully drains the next enqueued job: three 1-token chunks, then EOS."""
    def __init__(self, **kw):
        self.jobs = []
        self.total_enqueued = 0

    def enqueue(self, job):
        self.jobs.append(job)
        self.total_enqueued += 1

    def num_remaining_jobs(self):
        return len(self.jobs)

    def iterate(self):
        job = self.jobs.pop(0)
        for n in range(1, 4):
            yield {"stage": "streaming", "identifier": job.identifier,
                   "token_ids": torch.tensor([[5 + n]]), "eos": False}
        yield {"stage": "streaming", "identifier": job.identifier, "eos": True,
               "eos_reason": "stop_token"}


def fake_job(input_ids, max_new_tokens, stop_conditions, decode_special_tokens, identifier, seed):
    return types.SimpleNamespace(identifier = identifier, seed = seed)


def run_main(monkeypatch, tmp_path, target, resume = False, no_resume = False, overwrite = False):
    out = str(tmp_path / "trace.json")
    config = types.SimpleNamespace(eos_token_id_list = [999], stc = None)
    tokenizer = FakeTokenizer()
    gen_holder = {}

    def fake_init(args, load_override = None):
        gen = FakeGenerator()
        gen_holder["gen"] = gen
        return (types.SimpleNamespace(modules = []), config,
                types.SimpleNamespace(initialized = True), tokenizer, None, None, None)

    monkeypatch.setattr(sc_trace.model_init, "init", fake_init)
    monkeypatch.setattr(sc_trace, "Generator", lambda **kw: gen_holder["gen"])
    monkeypatch.setattr(sc_trace, "Job", fake_job)
    monkeypatch.setattr(sc_trace, "CONVERSATIONS",
                        [("prompt a", ["follow-up a"]), ("prompt b", ["follow-up b"])])
    args = types.SimpleNamespace(
        model_dir = "/m", api_model = None, offload = False,
        num_draft_tokens = 0, ngram_match_min = 0, ngram_corpus = None,
        dynamic_draft = False, draft_confidence = None,
        template_vars = {},
        output = out, cal_out = None, cal_rows = 250, cal_cols = 2048,
        target_tokens = target, max_new_tokens = 3072, max_epochs = 4, seed = 0,
        resume = resume, no_resume = no_resume, overwrite = overwrite, no_ckpt = False,
    )
    sc_trace.main(args)
    return gen_holder["gen"]


def write_ckpt(tmp_path, rows, total_in, total_out, done_waves, target):
    ckpt = str(tmp_path / "trace.json.ckpt.json")
    args = types.SimpleNamespace(
        model_dir = "/m", seed = 0, max_new_tokens = 3072, cal_rows = 250, cal_cols = 2048,
        template_vars = {}, api_model = None, max_epochs = 4)
    # template_vars must match what main() stores (DEFAULT_TEMPLATE_VARS, unfiltered: the fake
    # tokenizer never rejects a variable)
    sc_trace._save_ckpt(ckpt, args, dict(sc_trace.DEFAULT_TEMPLATE_VARS), target,
                        rows, total_in, total_out, done_waves)
    return ckpt


def test_fresh_run_writes_outputs_and_removes_ckpt(monkeypatch, tmp_path):
    # one epoch: 2 convs x 2 turns; inputs 5+5+7+7 = 24, outputs 3 x 4 = 12 -> 36 total
    gen = run_main(monkeypatch, tmp_path, target = 36)
    assert gen.total_enqueued == 4  # one job per conv per wave
    out = json.loads((tmp_path / "trace.json").read_text())
    assert len(out["rows"]) == 4
    assert out["meta"] == {"rows": 4, "input_tokens": 24, "output_tokens": 12}
    # the checkpoint is removed once the run finished; the packed rows are written
    assert not os.path.exists(str(tmp_path / "trace.json.ckpt.json"))
    assert os.path.exists(str(tmp_path / "trace.safetensors"))


def test_resume_skips_completed_waves(monkeypatch, tmp_path):
    # phase 1: a full run
    run_main(monkeypatch, tmp_path, target = 36)
    out1 = json.loads((tmp_path / "trace.json").read_text())
    # phase 2: simulate a kill after the last completed wave: restore the checkpoint from the
    # run's rows, and remove the final outputs as a kill would have left them
    ckpt = write_ckpt(tmp_path, out1["rows"], out1["meta"]["input_tokens"],
                      out1["meta"]["output_tokens"], {(0, 0), (0, 1)}, target = 36)
    (tmp_path / "trace.json").unlink()
    (tmp_path / "trace.safetensors").unlink()
    assert os.path.exists(ckpt)
    # phase 3: rerun with the same target: every wave is done, so the generator gets nothing
    gen = run_main(monkeypatch, tmp_path, target = 36)
    assert gen.total_enqueued == 0
    out3 = json.loads((tmp_path / "trace.json").read_text())
    assert out3["rows"] == out1["rows"]  # byte-identical restoration
    assert out3["meta"] == out1["meta"]
    assert not os.path.exists(ckpt)


def test_resume_continues_into_next_epoch(monkeypatch, tmp_path):
    # phase 1: full run at 36 (epoch 0 done)
    run_main(monkeypatch, tmp_path, target = 36)
    out1 = json.loads((tmp_path / "trace.json").read_text())
    # phase 2: killed after epoch 0; the checkpoint records epoch 0's rows/waves
    write_ckpt(tmp_path, out1["rows"], out1["meta"]["input_tokens"],
               out1["meta"]["output_tokens"], {(0, 0), (0, 1)}, target = 36)
    (tmp_path / "trace.json").unlink()
    (tmp_path / "trace.safetensors").unlink()
    # phase 3: resume with a higher target (52 = 36 + one epoch-1 wave: 2 jobs x 8 tokens):
    # epoch 0 is skipped, epoch 1 turn 0 runs with a clean per-epoch context
    gen = run_main(monkeypatch, tmp_path, target = 52)
    assert gen.total_enqueued == 2  # only the new epoch's first wave
    out3 = json.loads((tmp_path / "trace.json").read_text())
    assert len(out3["rows"]) == 6
    assert out3["rows"][:4] == out1["rows"]  # restored rows unchanged
    assert all(r["epoch"] == 1 and r["turn"] == 0 for r in out3["rows"][4:])
    assert out3["meta"]["input_tokens"] == 24 + 10 and out3["meta"]["output_tokens"] == 12 + 6
    assert not os.path.exists(str(tmp_path / "trace.json.ckpt.json"))


def test_resume_requires_checkpoint(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, tmp_path, target = 36, resume = True)


def test_overwrite_starts_fresh(monkeypatch, tmp_path):
    # a stale checkpoint is removed and not resumed when --overwrite is given
    run_main(monkeypatch, tmp_path, target = 36)
    out1 = json.loads((tmp_path / "trace.json").read_text())
    ckpt = write_ckpt(tmp_path, out1["rows"], out1["meta"]["input_tokens"],
                      out1["meta"]["output_tokens"], {(0, 0)}, target = 36)
    (tmp_path / "trace.json").unlink()
    (tmp_path / "trace.safetensors").unlink()
    gen = run_main(monkeypatch, tmp_path, target = 36, overwrite = True)
    assert gen.total_enqueued == 4  # fresh run: all waves re-run
    assert not os.path.exists(ckpt)


def test_no_resume_ignores_checkpoint(monkeypatch, tmp_path):
    # --no_resume: a present checkpoint is deleted and the run starts fresh
    run_main(monkeypatch, tmp_path, target = 36)
    out1 = json.loads((tmp_path / "trace.json").read_text())
    ckpt = write_ckpt(tmp_path, out1["rows"], out1["meta"]["input_tokens"],
                      out1["meta"]["output_tokens"], {(0, 0)}, target = 36)
    (tmp_path / "trace.json").unlink()
    (tmp_path / "trace.safetensors").unlink()
    gen = run_main(monkeypatch, tmp_path, target = 36, no_resume = True)
    assert gen.total_enqueued == 4  # fresh run: the checkpoint was ignored
    assert not os.path.exists(ckpt)