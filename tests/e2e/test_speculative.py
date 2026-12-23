"""
Speculative decoding is lossless: greedy generation with a drafter (MTP head, DFlash draft model, n-gram matching)
must produce the plain greedy continuation. Verification runs the target over several positions at once, which can
flip a genuine near-tie, so the sequences may diverge only at a position where the plain run's top two logits are
within NEAR_TIE of each other; everything before the first divergence must match exactly. Each case must also
actually accept drafted tokens, or it would not be testing the drafter.

Cases (DRAFT_CASES): registry role, model_init drafting arguments, and the prompt. The n-gram case uses a
repetitive prompt so the matcher has something to draft from. The hybrid cases (long suffix-match drafts over
the regular drafter, or alone) use a prompt the model continues by reciting its own context, so the suffix
automaton finds a match of at least the hybrid length; they must take at least one hybrid round, whose long
verification pass goes through the recurrent-state replay on the recurrent models.
"""

import pytest
import torch

from testlib.e2e import REFERENCE_TEXT, assert_greedy_equivalent, gpu_split, greedy, load_model

pytestmark = [pytest.mark.model(), pytest.mark.slow]

NEW_TOKENS = 96
PROMPT_TOKENS = 160
NEAR_TIE = 0.25             # max logit gap between the two candidates at a permitted divergence

_REPEAT_TEXT = "\n".join(f"item_{i:03d} = load_item({i}, cache = True)" for i in range(24))
# Verbatim recitation: the text, then its first half again; the greedy continuation is the second half
_RECITE_TEXT = REFERENCE_TEXT[:600] + "\n\n" + REFERENCE_TEXT[:300]
HYBRID = 24

DRAFT_CASES = {
    "mtp": ("mtp", lambda dirs: ["-mtp"], REFERENCE_TEXT),
    # Verification passes on a quantized cache take the Triton QC decode path (1 < q_len <= 16), which no
    # other case reaches: plain decode goes through the BC graph and prefill through the other kernel
    "mtp-qc": ("mtp", lambda dirs: ["-mtp", "-cq", "8,6"], REFERENCE_TEXT),
    "dflash": ("dense-8b", lambda dirs: ["-dm", dirs["dflash-8b"]], REFERENCE_TEXT),
    "ngram": ("dense", lambda dirs: ["-ngram", "2"], _REPEAT_TEXT),
    "ngram-recurrent": ("recurrent", lambda dirs: ["-ngram", "2"], _REPEAT_TEXT),
    "hybrid": ("dense", lambda dirs: ["-hdt", str(HYBRID)], _RECITE_TEXT),
    "hybrid-mtp": ("mtp", lambda dirs: ["-mtp", "-hdt", str(HYBRID)], _RECITE_TEXT),
    "hybrid-ngram-recurrent": ("recurrent", lambda dirs: ["-ngram", "2", "-hdt", str(HYBRID)], _RECITE_TEXT),
    # A recurrent (GDN) autoregressive drafter for a recurrent target of the same family: the draft runs a
    # token-by-token speculative pass on its own state pool and is settled by the verification
    "ar-recurrent": ("mtp", lambda dirs: ["-dm", dirs["recurrent"]], REFERENCE_TEXT),
    # A DFlash2 drafter whose sliding-window layers are window rings (recurrent states paired with the
    # target's), and the same drafter on a paged cache with -swa_full. The rings case prefills a prompt
    # longer than the drafter's window in one chunk, so the ring writer drops the chunk's own leading pages
    "dflash2-rings": ("dflash2-target", lambda dirs: ["-dm", dirs["dflash2-27b"], "-chunk_size", "4096"], REFERENCE_TEXT * 16),
    "dflash2-swa-full": ("dflash2-target", lambda dirs: ["-dm", dirs["dflash2-27b"], "-swa_full"], REFERENCE_TEXT),
    # Gemma4 assistant: reads the target's window rings, or its paged sliding layers with -swa_full
    "gemma4-assistant": ("gemma4-assistant-target", lambda dirs: ["-dm", dirs["gemma4-assistant"]], REFERENCE_TEXT),
    "gemma4-assistant-swa-full": ("gemma4-assistant-target", lambda dirs: ["-dm", dirs["gemma4-assistant"], "-swa_full"], REFERENCE_TEXT),
}
LONG_PROMPT_CASES = {"dflash2-rings"}
EXTRA_MODELS = {"ar-recurrent": ["recurrent"]}


@pytest.mark.parametrize("case", list(DRAFT_CASES))
@torch.inference_mode()
def test_drafting_is_lossless(case, model_registry, device):
    role, draft_args, text = DRAFT_CASES[case]
    entry = model_registry.get(role)
    if not entry.available:
        pytest.skip(f"test model '{role}' not available")
    dirs = {mid: model_registry.get(mid).path for mid in ([entry.draft] if entry.draft else []) + EXTRA_MODELS.get(case, [])}
    for mid, d in dirs.items():
        if not model_registry.get(mid).available:
            pytest.skip(f"draft model '{mid}' not available")

    hybrid = case.startswith("hybrid")
    with load_model(entry.path, device, *draft_args(dirs)) as lm:
        if case == "dflash2-rings":
            assert lm.draft_model.caps.get("recurrent_states"), "the drafter's sliding-window layers should be window rings"
        ids = lm.tokenizer.encode(text, add_bos = True)
        if not hybrid and case not in LONG_PROMPT_CASES:
            ids = ids[:, :PROMPT_TOKENS]
        plain = lm.generator(draft_model = None, draft_cache = None, ngram_match_min = 0, hybrid_draft_tokens = 0)
        ref_tokens, ref_logits, _ = greedy(plain, ids, NEW_TOKENS, return_logits = True)
        del plain
        gen = lm.generator()
        tokens, _, events = greedy(gen, ids, NEW_TOKENS)
        hybrid_rounds = gen.hybrid_rounds

    final = events.get("eos")
    assert final is not None and final.get("accepted_draft_tokens", 0) > 0, \
        f"{case}: no drafted tokens were accepted ({final and final.get('rejected_draft_tokens')} rejected)"
    if hybrid:
        assert hybrid_rounds > 0, f"{case}: no hybrid draft round fired"
    assert_greedy_equivalent(ref_tokens, ref_logits, tokens, NEAR_TIE, tag = case)


@pytest.mark.model("mtp")
@torch.inference_mode()
def test_mtp_private_kv(model_dir, device):
    """Skipping a draft or retrying a banned token must leave the same K/V as uninterrupted drafting."""
    from exllamav3 import Job
    from exllamav3.constants import PAGE_SIZE
    from exllamav3.generator.sampler import CustomSampler, SS_Argmax, SS_LogitBias

    with load_model(model_dir, device, "-mtp", "-ambs", "2") as lm:
        if lm.draft_model.caps.get("draft_uses_target_cache"):
            pytest.skip("shared-KV MTP drafter has no private draft cache")
        ids = lm.encode(max_tokens = 32)
        token = lm.tokenizer.encode("A", add_bos = False).item()
        replacement = lm.tokenizer.encode("B", add_bos = False).item()

        def run(width, ban = None):
            gen = lm.generator(draft_max_rows = 1, num_draft_tokens = 2)
            # End the verified prefix on a four-token boundary so the retry completes a QSA pool.
            job = Job(input_ids = ids[:, :-(width + 1)], max_new_tokens = 16, stop_conditions = [],
                      sampler = CustomSampler([SS_LogitBias({token: 500.0, replacement: 250.0}), SS_Argmax()]))
            gen.enqueue(job)
            gen.iterate()
            seq = job.sequences[0]
            start, end = seq.kv_position, ids.shape[-1]
            # Generators share cache storage. Poison the next rows, including any completed pooled
            # keys, so a missing write can't pass by reading the reference run's rows.
            page = seq.allocated_pages[0].page_index
            kv = [t[page, start * t.shape[1] // PAGE_SIZE:end * t.shape[1] // PAGE_SIZE]
                  for t in gen.draft_cache.get_all_tensors()]
            for t in kv:
                t.fill_(float("nan"))
            if ban:
                job.set_banned_strings([ban])
            if width:
                # Start the match inside verification, after accepting exactly width proposals.
                draft = gen.iterate_draftmodel_mtp_gen([], width)
                job.constrain_output_now(draft[:1].clone())
                events = []
                gen.iterate_gen(events, draft)
            elif not ban:
                gen.iterate_draftmodel_mtp_gen([], 1)
            else:
                events = gen.iterate()
            if ban:
                if ban == "AA":
                    events = gen.iterate()
                assert any(e.get("suppressed_text") == ban for e in events)
                assert any(e.get("text") == "B" for e in gen.iterate())
                assert seq.kv_position == end
            result = [t.clone() for t in kv]
            gen.cancel(job)
            return result

        for width in (0, 1, 2):
            ref = run(width)
            assert ref
            for ban in ("A", "AA"):  # rewind immediately or in the next round
                torch.testing.assert_close(run(width, ban), ref, rtol = 0, atol = 0)

        # Multi-step pause (crossing a 4-token QSA pool boundary) followed by resumed drafting.
        # Comparing paused gen.iterate() (draft_max_rows=1) against manual draft-then-single-token
        # steps keeps identical target q_len at every step, so the K/V must match bit-for-bit.
        def run_pause_resume(paused):
            gen = lm.generator(draft_max_rows = 1, num_draft_tokens = 2)
            # Plain greedy so resumed MTP proposals match the target and get accepted.
            job = Job(input_ids = ids[:, :-4], max_new_tokens = 24, stop_conditions = [],
                      sampler = CustomSampler([SS_Argmax()]))
            gen.enqueue(job)
            gen.iterate()
            seq = job.sequences[0]
            start = seq.kv_position
            end = start + 16
            page = seq.allocated_pages[0].page_index
            kv = [t[page, start * t.shape[1] // PAGE_SIZE:end * t.shape[1] // PAGE_SIZE]
                  for t in gen.draft_cache.get_all_tensors()]
            for t in kv:
                t.fill_(float("nan"))
            steps = 0
            while seq.kv_position < end:
                if steps < 5:
                    if paused:
                        gen.iterate()
                    else:
                        gen.iterate_draftmodel_mtp_gen([], 1)
                        gen.iterate_gen([], None)
                else:
                    gen.draft_max_rows = 0
                    gen.iterate()
                steps += 1
            result = [t.clone() for t in kv]
            accepted = job.accepted_draft_tokens
            gen.cancel(job)
            return result, accepted

        ref_pr, _ = run_pause_resume(False)
        res_pr, accepted_pr = run_pause_resume(True)
        assert accepted_pr > 0, "expected resumed MTP drafting to accept tokens after pause"
        torch.testing.assert_close(res_pr, ref_pr, rtol = 0, atol = 0)

        # Mixed batch: one job carries a valid mtp_last_hidden while its peer just rewound
        # (mtp_last_hidden is None, kv_position > 0), exercising the subset-row prefill path.
        gen = lm.generator(draft_max_rows = 0, num_draft_tokens = 2, max_batch_size = 2)
        job_a = Job(input_ids = ids[:, :-2], max_new_tokens = 16, stop_conditions = [],
                    sampler = CustomSampler([SS_LogitBias({token: 500.0}), SS_Argmax()]))
        job_b = Job(input_ids = ids[:, :-1], max_new_tokens = 16, stop_conditions = [],
                    sampler = CustomSampler([SS_LogitBias({token: 500.0, replacement: 250.0}), SS_Argmax()]))
        gen.enqueue(job_a)
        gen.enqueue(job_b)
        while not (job_a.is_prefill_done() and job_b.is_prefill_done()):
            gen.iterate()
        job_b.set_banned_strings(["A"])
        events = gen.iterate()
        assert any(e["job"] is job_b and e.get("suppressed_text") == "A" for e in events)
        assert job_a.mtp_last_hidden is not None and job_b.mtp_last_hidden is None
        seq_a, seq_b = job_a.sequences[0], job_b.sequences[0]
        page_a, page_b = seq_a.allocated_pages[0].page_index, seq_b.allocated_pages[0].page_index
        assert page_a != page_b
        pos_a = seq_a.kv_position
        kv_a = [t[page_a, pos_a:pos_a + 1] for t in gen.draft_cache.get_all_tensors() if t.shape[1] == PAGE_SIZE]
        for t in kv_a:
            t.fill_(float("nan"))
        events = gen.iterate()
        assert any(e["job"] is job_b and e.get("text") == "B" for e in events)
        for t in kv_a:
            assert not torch.isnan(t).any(), "subset-row MTP prefill left NaN in peer job's draft cache"
        gen.cancel(job_a)
        gen.cancel(job_b)


@pytest.mark.tp
@pytest.mark.multi_gpu(2)
@pytest.mark.parametrize("case", ["gemma4-assistant", "gemma4-assistant-swa-full"])
@torch.inference_mode()
def test_shared_cache_drafting_tensor_parallel(case, model_registry, devices):
    """
    A drafter that reads its target's cache in place, against a tensor-parallel target, whose cache is otherwise
    split across the devices: the load keeps the layers the drafter reads whole on the output device and puts
    the drafter there, and drafting is then as lossless as against a layer split
    """
    role, draft_args, text = DRAFT_CASES[case]
    entry = model_registry.get(role)
    if not entry.available:
        pytest.skip(f"test model '{role}' not available")
    dirs = {entry.draft: model_registry.get(entry.draft).path}
    if not model_registry.get(entry.draft).available:
        pytest.skip(f"draft model '{entry.draft}' not available")

    with load_model(entry.path, None, *draft_args(dirs), "-tp", "-gs", gpu_split(devices[:2])) as lm:
        model = lm.model
        assert model.loaded_tp
        for key in lm.draft_model.target_source_keys():
            for d in model.active_devices:
                first, last, _ = model.plan[d][key]
                assert (last > first) == (d == model.tp_output_device), f"{key} is not whole on the output device"
        ids = lm.tokenizer.encode(text, add_bos = True)[:, :PROMPT_TOKENS]
        plain = lm.generator(draft_model = None, draft_cache = None)
        ref_tokens, ref_logits, _ = greedy(plain, ids, NEW_TOKENS, return_logits = True)
        del plain
        tokens, _, events = greedy(lm.generator(), ids, NEW_TOKENS)

    final = events.get("eos")
    assert final is not None and final.get("accepted_draft_tokens", 0) > 0, \
        f"{case}: no drafted tokens were accepted ({final and final.get('rejected_draft_tokens')} rejected)"
    assert_greedy_equivalent(ref_tokens, ref_logits, tokens, NEAR_TIE, tag = f"{case}-tp")


@pytest.mark.parametrize("case", ["mtp", "dflash", "dflash2-swa-full", "gemma4-assistant"])
@torch.inference_mode()
def test_sparse_head_drafting_is_lossless(case, model_registry, device):
    """
    Drafting through the dynamic sparse LM head (Generator(sparse_draft_head = ...)) is as lossless as the full
    head for every drafter that borrows the target's head (MTP argmax, DFlash argmax, DFlash2 top-k into the
    selector walk): verification never touches the subset. The head must actually have been in use (target
    tokens were looked up against the subset), and the probe rounds must have fired. The evidence threshold is
    lowered so a short test prompt qualifies as enough history
    """
    role, draft_args, _ = DRAFT_CASES[case]
    entry = model_registry.get(role)
    if not entry.available:
        pytest.skip(f"test model '{role}' not available")
    dirs = {mid: model_registry.get(mid).path for mid in ([entry.draft] if entry.draft else [])}
    for mid in dirs:
        if not model_registry.get(mid).available:
            pytest.skip(f"draft model '{mid}' not available")
    with load_model(entry.path, device, *draft_args(dirs)) as lm:
        ids = lm.tokenizer.encode(REFERENCE_TEXT, add_bos = True)[:, :PROMPT_TOKENS]
        plain = lm.generator(draft_model = None, draft_cache = None)
        ref_tokens, ref_logits, _ = greedy(plain, ids, NEW_TOKENS, return_logits = True)
        del plain
        gen = lm.generator(sparse_draft_head = 4096)
        sh = gen.sparse_head
        assert sh is not None and sh.t_full is not None and sh.t_sparse is not None
        sh.min_evidence = 1.0
        sh.probe_interval = 4
        tokens, _, events = greedy(gen, ids, NEW_TOKENS)
        st = sh.stats()
    final = events.get("eos")
    assert final is not None and final.get("accepted_draft_tokens", 0) > 0, "no drafted tokens were accepted"
    assert st["lookups"] > 0 and st["rounds"] > 0 and st["probes"] > 0, st
    assert st["active"] > 0 and torch.equal(sh.member[sh.cols[:st["active"]]], torch.arange(st["active"], device = sh.device))
    assert_greedy_equivalent(ref_tokens, ref_logits, tokens, NEAR_TIE, tag = f"{case}-sparse-head")


@pytest.mark.parametrize("case", ["dflash"])
@torch.inference_mode()
def test_ze_taped_sampling_is_exact_with_draft(case, model_registry, device):
    from exllamav3.generator.sampler import ComboSampler

    entry = model_registry.get("dense-8b")
    if not entry.available or not entry.draft or not model_registry.get(entry.draft).available:
        pytest.skip("dflash target/draft not available")
    draft_dir = model_registry.get(entry.draft).path
    with load_model(entry.path, device, "-dm", draft_dir) as lm:
        ids = lm.tokenizer.encode(REFERENCE_TEXT, add_bos=True)[:, :PROMPT_TOKENS]
        sampler = ComboSampler(temperature=1.0, top_k=64, top_p=0.95)
        plain = lm.generator(draft_model=None, draft_cache=None, ngram_match_min=0,
                             hybrid_draft_tokens=0, spec_mode="ze")
        ref_tokens, _, _ = greedy(plain, ids, NEW_TOKENS, sampler=sampler, seed=1234, spec_mode="ze")
        del plain
        gen = lm.generator(spec_mode="ze")
        tokens, _, events = greedy(gen, ids, NEW_TOKENS, sampler=sampler, seed=1234, spec_mode="ze")
    assert tokens == ref_tokens, "ZE taped drafted run diverged from taped plain run"
    assert events.get("eos", {}).get("accepted_draft_tokens", 0) > 0, "no draft tokens accepted"
