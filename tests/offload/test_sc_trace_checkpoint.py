"""
CPU-only unit tests for sc_trace's wave checkpointing and resume.

The calibration trace is collected over a handful of long waves (every conversation's turn t as
one concurrent batch); a kill mid-run used to lose the whole run (cal_trace.json is written only
once, at the end). Now a checkpoint <output>.ckpt.json is rewritten atomically after every
completed wave, and a rerun skips the completed waves, restoring the rows and token counters and
rebuilding each conversation's message history deterministically from the stored rows. These
tests exercise save/load/validation, the conversation rebuild and the resume invariants — no
model, no GPU, no generation.
"""

import json
import os
import types

import pytest
import torch

import sc_trace

pytestmark = [pytest.mark.nogpu]


def fake_args(**kw):
    base = dict(
        model_dir = "/m",
        seed = 0,
        max_new_tokens = 3072,
        cal_rows = 250,
        cal_cols = 2048,
        template_vars = {},
        api_model = None,
        target_tokens = None,
        max_epochs = 4,
        resume = False,
        no_resume = False,
        overwrite = False,
        no_ckpt = False,
        output = "/out/trace.json",
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


def row(conv, turn, epoch = 0, n_in = 10, n_out = 20):
    return {
        "conversation": conv, "turn": turn, "epoch": epoch, "eos_reason": "stop_token",
        "input_ids": list(range(n_in)),
        "response_ids": [100 + i for i in range(n_out)],
    }


class FakeTokenizer:
    """Just enough for clean_response_for_context: a decode that ignores special-token handling."""
    def decode(self, ids, decode_special_tokens = True):
        return "RESP"


def write_ckpt(path, rows, done_waves, args = None, **over):
    """Write a checkpoint with consistent counters unless overridden, return (total_in, total_out)."""
    args = args or fake_args()
    total_in = sum(len(r["input_ids"]) for r in rows)
    total_out = sum(len(r["response_ids"]) for r in rows)
    data = {
        "version": sc_trace.CKPT_VERSION,
        "model": args.model_dir,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "cal_rows": args.cal_rows,
        "cal_cols": args.cal_cols,
        "template_vars": {},
        "api_model": None,
        "target_tokens": 512000,
        "max_epochs": 4,
        "total_in": total_in,
        "total_out": total_out,
        "rows": rows,
        "done_waves": sorted([list(w) for w in done_waves]),
    }
    data.update(over)
    with open(path, "w") as f:
        json.dump(data, f)
    return total_in, total_out


# --- save / load round-trip ---------------------------------------------------------------

def test_ckpt_path_for():
    assert sc_trace._ckpt_path_for("/a/b/trace.json") == "/a/b/trace.json.ckpt.json"


def test_save_load_roundtrip(tmp_path):
    path = str(tmp_path / "trace.ckpt.json")
    rows = [row(0, 0), row(1, 0), row(0, 1)]
    args = fake_args()
    sc_trace._save_ckpt(path, args, {}, 512000, rows, 30, 60, {(0, 0), (0, 1)})

    got_rows, tin, tout, done = sc_trace._load_ckpt(path, args, {})
    assert [(r["conversation"], r["turn"], r["epoch"]) for r in got_rows] == \
           [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    assert (tin, tout) == (30, 60)
    assert done == {(0, 0), (0, 1)}
    # atomic save: no tmp file left behind
    assert not os.path.exists(path + ".tmp")


def test_save_is_atomic_overwrite(tmp_path):
    # a second save replaces the first wholesale (done waves grow, rows grow)
    path = str(tmp_path / "trace.ckpt.json")
    args = fake_args()
    sc_trace._save_ckpt(path, args, {}, 512000, [row(0, 0)], 10, 20, {(0, 0)})
    sc_trace._save_ckpt(path, args, {}, 512000, [row(0, 0), row(0, 1)], 20, 40, {(0, 0), (0, 1)})
    got_rows, tin, tout, done = sc_trace._load_ckpt(path, args, {})
    assert len(got_rows) == 2 and (tin, tout) == (20, 40)
    assert done == {(0, 0), (0, 1)}


# --- validation ----------------------------------------------------------------------------

def test_load_ckpt_rejects_model(tmp_path):
    path = str(tmp_path / "c.json")
    write_ckpt(path, [row(0, 0)], {(0, 0)})
    with pytest.raises(ValueError, match = "model"):
        sc_trace._load_ckpt(path, fake_args(model_dir = "/other"), {})


def test_load_ckpt_rejects_seed(tmp_path):
    path = str(tmp_path / "c.json")
    write_ckpt(path, [row(0, 0)], {(0, 0)})
    with pytest.raises(ValueError, match = "seed"):
        sc_trace._load_ckpt(path, fake_args(seed = 1), {})


def test_load_ckpt_rejects_max_new_tokens(tmp_path):
    path = str(tmp_path / "c.json")
    write_ckpt(path, [row(0, 0)], {(0, 0)})
    with pytest.raises(ValueError, match = "max_new_tokens"):
        sc_trace._load_ckpt(path, fake_args(max_new_tokens = 1024), {})


def test_load_ckpt_rejects_cal_cols(tmp_path):
    path = str(tmp_path / "c.json")
    write_ckpt(path, [row(0, 0)], {(0, 0)})
    with pytest.raises(ValueError, match = "cal_cols"):
        sc_trace._load_ckpt(path, fake_args(cal_cols = 4096), {})


def test_load_ckpt_rejects_template_vars(tmp_path):
    path = str(tmp_path / "c.json")
    write_ckpt(path, [row(0, 0)], {(0, 0)})
    with pytest.raises(ValueError, match = "template"):
        sc_trace._load_ckpt(path, fake_args(), {"a": 1})


def test_load_ckpt_rejects_api_source_switch(tmp_path):
    path = str(tmp_path / "c.json")
    write_ckpt(path, [row(0, 0)], {(0, 0)})
    # local checkpoint vs API run (and vice versa)
    with pytest.raises(ValueError, match = "API/local"):
        sc_trace._load_ckpt(path, fake_args(api_model = "org/model"), {})
    write_ckpt(path, [row(0, 0)], {(0, 0)}, api_model = "org/model")
    with pytest.raises(ValueError, match = "API/local"):
        sc_trace._load_ckpt(path, fake_args(), {})


def test_load_ckpt_lenient_target_and_epochs(tmp_path):
    # target_tokens / max_epochs only decide when the loop stops, not what a wave produces:
    # a resume with a changed target/epoch count must not be rejected
    path = str(tmp_path / "c.json")
    write_ckpt(path, [row(0, 0)], {(0, 0)})
    got_rows, tin, tout, done = sc_trace._load_ckpt(
        path, fake_args(target_tokens = 999, max_epochs = 7), {})
    assert len(got_rows) == 1 and done == {(0, 0)}


def test_load_ckpt_rejects_counter_mismatch(tmp_path):
    path = str(tmp_path / "c.json")
    write_ckpt(path, [row(0, 0)], {(0, 0)}, total_in = 999)
    with pytest.raises(ValueError, match = "counters"):
        sc_trace._load_ckpt(path, fake_args(), {})


def test_load_ckpt_rejects_noncontiguous_waves(tmp_path):
    path = str(tmp_path / "c.json")
    write_ckpt(path, [row(0, 0), row(0, 2)], {(0, 0), (0, 2)})
    with pytest.raises(ValueError, match = "contiguous"):
        sc_trace._load_ckpt(path, fake_args(), {})


def test_load_ckpt_rejects_bad_version(tmp_path):
    path = str(tmp_path / "c.json")
    write_ckpt(path, [row(0, 0)], {(0, 0)}, version = 99)
    with pytest.raises(ValueError, match = "version"):
        sc_trace._load_ckpt(path, fake_args(), {})


# --- conversation rebuild ------------------------------------------------------------------

def test_rebuild_convs_survived_conversation(tmp_path):
    convs = [{"messages": [], "turns": ["u0", "u1"], "alive": True}]
    rows = [row(0, 0), row(0, 1)]
    sc_trace._rebuild_convs(convs, 0, rows, {(0, 0), (0, 1)}, FakeTokenizer())
    assert convs[0]["alive"] is True
    assert [m["role"] for m in convs[0]["messages"]] == ["user", "assistant", "user", "assistant"]
    assert convs[0]["messages"][0] == {"role": "user", "content": "u0"}
    assert convs[0]["messages"][1] == {"role": "assistant", "content": "RESP"}
    assert convs[0]["messages"][2] == {"role": "user", "content": "u1"}


def test_rebuild_convs_died_at_turn_zero(tmp_path):
    # no rows at all: the first response was empty, the conversation died immediately
    convs = [{"messages": [], "turns": ["u0", "u1"], "alive": True}]
    sc_trace._rebuild_convs(convs, 0, [], {(0, 0), (0, 1)}, FakeTokenizer())
    assert convs[0]["alive"] is False
    assert convs[0]["messages"] == []


def test_rebuild_convs_died_mid_epoch(tmp_path):
    # row for turn 0 only, three waves done: died at turn 1; context ends at the last good turn
    convs = [{"messages": [], "turns": ["u0", "u1", "u2"], "alive": True}]
    rows = [row(0, 0)]
    sc_trace._rebuild_convs(convs, 0, rows, {(0, 0), (0, 1), (0, 2)}, FakeTokenizer())
    assert convs[0]["alive"] is False
    assert [m["role"] for m in convs[0]["messages"]] == ["user", "assistant"]


def test_rebuild_convs_single_turn_conv_with_later_waves(tmp_path):
    # a 1-turn conversation with a good turn 0 stays alive even though later waves exist
    # (it simply takes part in no more waves); it is not mistaken for dead
    convs = [{"messages": [], "turns": ["u0"], "alive": True}]
    rows = [row(0, 0)]
    sc_trace._rebuild_convs(convs, 0, rows, {(0, 0), (0, 1), (0, 2)}, FakeTokenizer())
    assert convs[0]["alive"] is True
    assert [m["role"] for m in convs[0]["messages"]] == ["user", "assistant"]


def test_rebuild_convs_fresh_epoch_all_alive(tmp_path):
    # resuming at a new epoch: no done waves for it, no rows for it -> everything starts fresh
    convs = [{"messages": [], "turns": ["u0", "u1"], "alive": True},
             {"messages": [], "turns": ["v0"], "alive": True}]
    rows = [row(0, 0, epoch = 1)]  # rows of a *later* epoch must not leak in
    sc_trace._rebuild_convs(convs, 0, rows, {(1, 0)}, FakeTokenizer())
    assert all(c["alive"] for c in convs)
    assert all(c["messages"] == [] for c in convs)


def test_rebuild_convs_api_rows_use_stored_content(tmp_path):
    # API rows store the raw API content verbatim (assistant_content); the rebuild uses it
    # as-is instead of re-rendering the response ids
    convs = [{"messages": [], "turns": ["u0"], "alive": True}]
    r = row(0, 0)
    r["assistant_content"] = "API ANSWER"
    sc_trace._rebuild_convs(convs, 0, [r], {(0, 0)}, FakeTokenizer())
    assert convs[0]["alive"] is True
    assert convs[0]["messages"][1] == {"role": "assistant", "content": "API ANSWER"}


# --- fail-fast output-path guard -----------------------------------------------------------

def _path_args(output, cal_out = None):
    return types.SimpleNamespace(output = output, cal_out = cal_out)


def test_output_path_missing_dir_exits(tmp_path):
    # a bad -o path must fail in seconds (before any load/sampling), not after a multi-hour run
    with pytest.raises(SystemExit):
        sc_trace._assert_output_paths(_path_args(str(tmp_path / "nope" / "trace.json")))


def test_output_path_writable_ok(tmp_path):
    # an existing writable directory is fine (cal_out None -> derived from output, same dir)
    sc_trace._assert_output_paths(_path_args(str(tmp_path / "trace.json")))  # no raise


def test_cal_out_bad_dir_exits(tmp_path):
    # output dir ok, but an explicit -co in a missing dir is caught too
    with pytest.raises(SystemExit):
        sc_trace._assert_output_paths(
            _path_args(str(tmp_path / "trace.json"), str(tmp_path / "bad" / "cal.safetensors")))