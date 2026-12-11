"""
A job cancelled during prefill leaves a recurrent checkpoint where its prefill stopped, so a retry of the same
prompt (a client that timed out and resends it) resumes there instead of at the last prefill interval checkpoint,
which can be up to recurrent_checkpoint_interval_pp tokens back. The retry's output must match a run of the same
prompt on a fresh page table.
"""
import argparse
import inspect

import pytest
import torch

from exllamav3 import model_init, Generator, Job, ArgmaxSampler
from exllamav3.constants import PAGE_SIZE

pytestmark = pytest.mark.model("recurrent")

CACHE = 16384
CHUNK = 2048
PROMPT = 12000


def init_model(model_dir, device):
    p = argparse.ArgumentParser()
    model_init.add_args(p, **{n: True for n in inspect.signature(model_init.add_args).parameters if "draft" in n})
    return model_init.init(p.parse_args(["-m", model_dir, "-cs", str(CACHE)]), quiet = True, progress = False,
                           device = device)


@pytest.fixture(scope = "module")
def loaded(model_registry, device):
    r = init_model(model_registry.get("recurrent").path, device)
    yield r
    r[0].unload()


def make_generator(loaded):
    model, config, cache, tokenizer = loaded[:4]
    return Generator(model = model, cache = cache, tokenizer = tokenizer, max_chunk_size = CHUNK)


def run(gen, ids):
    gen.enqueue(Job(input_ids = ids, max_new_tokens = 16, sampler = ArgmaxSampler()))
    tokens, last = [], None
    while gen.num_remaining_jobs():
        for r in gen.iterate():
            if r.get("stage") == "streaming":
                tokens.append(r["token_ids"])
                if r.get("eos"):
                    last = r
    return torch.cat(tokens, dim = -1), last


@torch.inference_mode()
def test_retry_resumes_where_a_cancelled_prefill_stopped(loaded):
    torch.manual_seed(0)
    ids = torch.randint(1000, 20000, (1, PROMPT), dtype = torch.long)

    # Reference on a fresh page table: nothing cached
    reference, last = run(make_generator(loaded), ids)
    assert last["cached_tokens"] == 0

    gen = make_generator(loaded)
    assert gen.recurrent_checkpoint_interval_pp > PROMPT, "no prefill interval checkpoint may land in the prompt"
    job = Job(input_ids = ids, max_new_tokens = 16, sampler = ArgmaxSampler())
    gen.enqueue(job)
    while job.sequences[0].kv_position < PROMPT // 2:
        gen.iterate()
    stopped = job.sequences[0].kv_position
    assert 0 < stopped < PROMPT - 1 and stopped % PAGE_SIZE == 0
    gen.cancel(job)

    output, last = run(gen, ids)
    assert last["cached_tokens"] == stopped, "the retry did not resume where the cancelled prefill stopped"
    assert torch.equal(output, reference), "resuming from the cancel checkpoint changed the output"
