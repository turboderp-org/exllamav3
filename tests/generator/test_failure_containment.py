"""
Regression tests for per-job failure containment in Generator.

A job whose allocate_pages(), prefill() or receive_sample() raises must not take the generator
down with it: the failure is contained by Generator.reap_failed_job, which releases the job's
resources, drops it from the active set and emits an error result carrying the standard
serial/stage/eos contract. Without containment the exception escapes to
AsyncGenerator._run_iteration, which latches self.error permanently and makes the generator
unusable for every subsequent job.

No GPU or model is required: Generator is instantiated via __new__ and given stub jobs, so the
test exercises only the scheduling/cleanup logic. The generation-phase test drives
Generator.iterate_gen's single-token decode path on host tensors: the staging kernel is host-side,
and its pinned arena/buffer are swapped for unpinned ones so nothing needs a device.
"""

import logging
from types import SimpleNamespace

import pytest
import torch

from exllamav3 import ArgmaxSampler
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.generator import Generator
from exllamav3.generator.async_generator import AsyncGenerator

pytestmark = pytest.mark.nogpu


class StubPagetable:
    def num_unreferenced_pages(self):
        return 1 << 30


class StubSequence:
    pass


class StubJob:
    def __init__(self, name, fail_in = None):
        self.name = name
        self.fail_in = fail_in
        self.sequences = [StubSequence()]
        self.serial_number = None
        self.identifier = name
        self.deallocated = False

    def current_new_pages_required(self):
        return 1

    def activate(self):
        pass

    def allocate_pages(self):
        if self.fail_in == "allocate_pages":
            raise RuntimeError(f"allocation failure for {self.name}")

    def is_prefill_done(self):
        return False

    def prefill(self, results, chunk_size = None):
        if self.fail_in == "prefill":
            raise RuntimeError(f"prefill failure for {self.name}")

    def deallocate_pages(self):
        if self.fail_in == "deallocate_pages":
            raise RuntimeError(f"deallocation failure for {self.name}")
        self.deallocated = True


def make_generator(pending, active = (), max_batch_size = 16):
    generator = Generator.__new__(Generator)
    generator.pipeline = None
    generator.pagetable = StubPagetable()
    generator.pending_jobs = list(pending)
    generator.active_jobs = list(active)
    generator.max_batch_size = max_batch_size
    # No disk tier: iterate() consults it after the job stages
    generator.disk_page_cache = None
    generator.disk_cache_write_interval = 0
    generator.model = SimpleNamespace(config = SimpleNamespace())
    generator.sparse_head = None
    generator._decode_hot = False
    return generator


def test_reap_result_contract():
    job = StubJob("a")
    job.serial_number = 7
    generator = make_generator([], active = [job])
    results = []
    error = RuntimeError("boom")
    generator.reap_failed_job(job, error, results)
    assert len(results) == 1
    r = results[0]
    assert r["job"] is job
    assert r["serial"] == 7
    assert r["stage"] == "error"
    assert r["eos"]
    assert r["error"] is error
    assert job not in generator.active_jobs
    assert job.deallocated


def test_failing_allocate_pages_is_contained():
    bad = StubJob("bad", fail_in = "allocate_pages")
    good = StubJob("good")
    bad.serial_number = 1
    good.serial_number = 2
    generator = make_generator([bad, good])
    results = []
    generator.iterate_start_jobs(results)
    assert bad not in generator.active_jobs
    assert good in generator.active_jobs
    assert good not in generator.pending_jobs
    assert bad not in generator.pending_jobs
    error_results = [r for r in results if r.get("stage") == "error"]
    assert len(error_results) == 1
    assert error_results[0]["job"] is bad
    assert isinstance(error_results[0]["error"], RuntimeError)
    started = [r for r in results if r.get("stage") == "started"]
    assert len(started) == 1
    assert started[0]["job"] is good


def test_deallocate_failure_is_contained_and_logged():
    job = StubJob("a", fail_in = "deallocate_pages")
    job.serial_number = 3
    generator = make_generator([], active = [job])
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    capture = Capture()
    logging.getLogger("exllamav3.generator.generator").addHandler(capture)
    try:
        generator.reap_failed_job(job, RuntimeError("boom"), [])
    finally:
        logging.getLogger("exllamav3.generator.generator").removeHandler(capture)
    assert job not in generator.active_jobs
    assert any("stranded" in r.getMessage() for r in records)


def test_failing_prefill_is_contained_in_iterate():
    bad = StubJob("bad", fail_in = "prefill")
    good = StubJob("good")
    for i, job in enumerate((bad, good)):
        job.serial_number = i
    generator = make_generator([], active = [bad, good])
    generator.cache = type("C", (), {"initialized": True})()
    generator.draft_cache = None
    generator.recurrent_cache = None
    generator.draft_model = None
    generator.max_chunk_size = 2048
    generator.shared_chunk_size = 2048
    generator.prefill_cooldown = 0
    generator.prefill_cooldown_left = 0
    generator.prefill_rotation = 0
    generator.ngram_match_min = 0
    generator.hybrid_draft_tokens = 0
    generator.visualizer = None
    generator.iterate_gen = lambda results, draft_tokens = None: None
    results = generator.iterate()
    assert bad not in generator.active_jobs
    assert good in generator.active_jobs
    error_results = [r for r in results if r.get("stage") == "error"]
    assert len(error_results) == 1
    assert error_results[0]["job"] is bad


def test_async_deliver_error_as_raw_exception():
    job = object()
    delivered = []

    class StubAsyncJob:
        def put_result(self, result):
            delivered.append(result)

    wrapper = AsyncGenerator.__new__(AsyncGenerator)
    wrapper.jobs = {job: StubAsyncJob()}
    error = RuntimeError("boom")
    wrapper.deliver_results([{"job": job, "serial": 0, "stage": "error", "eos": True, "error": error}])
    assert len(delivered) == 1
    assert delivered[0] is error
    assert job not in wrapper.jobs

    # Normal results still pass through as dicts; eos removes the job
    job2 = object()
    wrapper.jobs = {job2: StubAsyncJob()}
    wrapper.deliver_results([{"job": job2, "serial": 1, "stage": "streaming", "eos": False}])
    assert isinstance(delivered[1], dict)
    assert job2 in wrapper.jobs
    wrapper.deliver_results([{"job": job2, "serial": 1, "stage": "eos", "eos": True}])
    assert job2 not in wrapper.jobs


def test_sync_generate_raises_on_error_result():
    generator = Generator.__new__(Generator)
    generator.pipeline = None

    def fake_enqueue(job):
        job.serial_number = 0
        return 0

    remaining = iter([True, True, False])
    error = RuntimeError("sync-raise-probe")

    def fake_iterate():
        return [{
            "job": None,
            "serial": 0,
            "stage": "error",
            "eos": True,
            "error": error,
        }]

    generator.enqueue = fake_enqueue
    generator.num_remaining_jobs = lambda: next(remaining)
    generator.iterate = fake_iterate
    generator.clear_queue = lambda: None

    class StubTokenizer:
        def encode(self, p, **kwargs):
            return torch.tensor([[1, 2, 3]], dtype = torch.long)

    generator.tokenizer = StubTokenizer()

    with pytest.raises(RuntimeError) as ctx:
        generator.generate(
            "hello",
            max_new_tokens = 8,
            sampler = ArgmaxSampler(),
        )
    assert ctx.value is error


class StubTokenIds:
    def __init__(self, length):
        self.tensor = torch.arange(length, dtype = torch.long)

    def __len__(self):
        return self.tensor.shape[-1]

    def torch_slice(self, a, b):
        return self.tensor[a:b]


class StubCachePage:
    def __init__(self, kv_position):
        self.ref_count = 1
        self.kv_position = kv_position
        self.sequence = torch.zeros(PAGE_SIZE, dtype = torch.long)
        self.can_revert = True


class StubDecodeSequence:
    """A sequence mid-generation, as iterate_gen's decode-row staging expects it"""
    def __init__(self, kv_position = 300):
        self.kv_position = kv_position
        self.sequence_ids = StubTokenIds(kv_position + 1)
        self.block_index_tensor = torch.arange(16, dtype = torch.int32)
        # Each page reports how many of its slots hold tokens: full for the pages behind, the
        # remainder for the one the sequence ends in (reject_remainder walks those back)
        self.allocated_pages = [
            StubCachePage(min(kv_position - p * PAGE_SIZE, PAGE_SIZE))
            for p in range(kv_position // PAGE_SIZE + 1)
        ]


class StubDecodeJob:
    def __init__(self, name, fail_in = None, fail_at = None, token = 5, draft = False):
        self.name = name
        self.fail_in = fail_in
        self.fail_at = fail_at
        self.sequences = [StubDecodeSequence()]
        self.serial_number = 0
        self.identifier = name
        self.embeddings = []
        self.filters = []
        self.filter_futures = []
        self.logit_masks = []
        self.new_tokens = 1
        self.min_new_tokens = -1
        self.time_first_token = 0.0
        self.recurrent_state = None
        # draft keeps the job off the batched-readback path (a non-None checkpoint does that), so the
        # verification walk runs serially and the harness needs no rng or sampler stub
        self.checkpoint = "carried" if draft else None
        self.forced_ids = None
        self.checkpoint_rewound = False
        self.rejected_draft_tokens = 0
        self.accepted_draft_tokens = 0
        self.draft_stats = []
        self.token = token
        self.sample_count = 0
        self.deallocated = False

    def is_prefill_done(self):
        return True

    def get_max_seq_len(self):
        return len(self.sequences[0].sequence_ids)

    def prepare_logit_mask(self):
        pass

    def prepare_sampling_past_ids(self):
        pass

    def receive_logits(self, token_logits):
        return (torch.zeros(1, dtype = torch.long), None, None, None)

    def receive_sample(self, token_logits, next_token, next_k_tokens, next_k_probs, next_prob, results):
        self.sample_count += 1
        if self.fail_in == "receive_sample" and (self.fail_at is None or self.sample_count > self.fail_at):
            raise RuntimeError(f"sampling failure for {self.name}")
        return False, torch.tensor([self.token]), None

    def deallocate_pages(self):
        self.deallocated = True

    def get_input_ids_list(self, draft_tokens = None, idx = 0, add_to_cache = False):
        # A draft round is not a decode row, so it takes the general staging branch
        width = 1 + (draft_tokens.shape[-1] if draft_tokens is not None else 0)
        return [torch.zeros((1, width), dtype = torch.long)]


class StubDecodeModel:
    caps = {}
    loaded_tp = False

    def __init__(self, window = 1):
        self.window = window      # logits positions per row: 1 for a decode round, W for a draft round
        self.prefetched = []

    def forward(self, input_ids, params):
        rows = input_ids.shape[0]
        params["export_states"] = [torch.zeros((rows, self.window, 4))]
        return torch.zeros((rows, self.window, 8))

    def prefetch_tokens(self, ids):
        self.prefetched.extend(ids)


class StubDraftModel:
    """Records what a round asks of the drafter, so a failed job's row can be checked for silence"""
    draft_verifier_params = {}

    def __init__(self):
        self.prefill_calls = []
        self.kv_updates = []

    def prefill(self, ids, params):
        self.prefill_calls.append(ids)

    def update_kv_from_target(self, target_hidden, cache, lengths, params):
        self.kv_updates.append(lengths)


def _cpu_stage_arena(self, rows: int, width: int, with_positions: bool):
    """_stage_arena without the pinned allocation"""
    key = (rows, width, with_positions)
    arena = self.stage_arenas.get(key)
    if arena is None:
        n = rows * width + rows * (2 if with_positions else 1)
        host = torch.zeros((n,), dtype = torch.int32)
        arena = self.stage_arenas[key] = (host, Generator._arena_views(host, rows, width, with_positions), {})
    return arena


def _cpu_staging(self, name, rows: int, width: int | None = None, dtype = torch.int32):
    """_staging without the pinned allocation"""
    key = (name, width)
    buf = self.staging_buffers.get(key)
    if buf is None or buf.shape[0] < rows:
        alloc_rows = max(rows, 32)
        shape = (alloc_rows,) if width is None else (alloc_rows, width)
        buf = self.staging_buffers[key] = torch.zeros(shape, dtype = dtype)
    return buf[:rows]


def make_decode_generator(jobs, window = 1, draft_model = None):
    """A generator with one prefill-done batch of jobs, enough for a decode or a draft round"""
    generator = Generator.__new__(Generator)
    generator.active_jobs = list(jobs)
    generator.pending_jobs = []
    generator.model = StubDecodeModel(window)
    generator.cache = type("C", (), {"initialized": True})()
    generator.draft_cache = object() if draft_model is not None else None
    generator.draft_model = draft_model
    generator.mtp_draft = False
    generator.dflash_draft = False
    generator.draft_recurrent = False
    generator.target_recurrent = False
    generator.ngram_match_min = 0
    generator.recurrent_cache = None
    generator.sparse_head = None
    generator.draft_calibrator = None
    generator._draft_conf_round = None
    generator.record_draft_stats = False
    generator.prev_ids = None
    generator.stage_devices = []
    generator.stage_arenas = {}
    generator.staging_buffers = {}
    generator.sample_pinned = torch.zeros((8, 1), dtype = torch.long)
    generator.draft_sample_pinned = torch.zeros((32, max(window, 1)), dtype = torch.long)
    generator.num_remaining_jobs = lambda: 1
    generator.on_queue_drained = lambda: None
    generator._sync_verify_pass = lambda device: None
    generator._stage_arena = _cpu_stage_arena.__get__(generator)
    generator._staging = _cpu_staging.__get__(generator)
    return generator


def test_failing_receive_sample_is_contained_in_iterate_gen():
    """The sampling phase reaps a failing job like prefill does, so the round's other jobs and every
    later request keep their generator. Without it the exception escapes iterate_gen and latches
    AsyncGenerator.error, which takes down every job in flight"""
    bad = StubDecodeJob("bad", fail_in = "receive_sample")
    good = StubDecodeJob("good")
    for i, job in enumerate((bad, good)):
        job.serial_number = i
    generator = make_decode_generator([bad, good])
    results = []
    generator.iterate_gen(results)
    assert bad.deallocated
    assert bad not in generator.active_jobs
    assert good in generator.active_jobs
    error_results = [r for r in results if r.get("stage") == "error"]
    assert len(error_results) == 1
    assert error_results[0]["job"] is bad
    assert isinstance(error_results[0]["error"], RuntimeError)


def test_queue_still_drains_when_the_only_job_fails():
    """Reaping the failed job shrinks active_jobs mid-round, and the defrag check at the end of the
    round asks whether the round emptied the queue. Capturing "was there work" after the reap would
    read the emptied queue as an idle one and skip on_queue_drained() -- the checkpoint pruning,
    defrag and inference-mode switch that only run on that transition"""
    bad = StubDecodeJob("bad", fail_in = "receive_sample")
    generator = make_decode_generator([bad])
    drained = []
    generator.num_remaining_jobs = lambda: len(generator.pending_jobs) + len(generator.active_jobs)
    generator.on_queue_drained = lambda: drained.append(1)
    generator.iterate_gen([])
    assert bad.deallocated
    assert drained == [1]


def test_draft_round_does_not_prefetch_a_failed_job_s_token():
    """A job that fails at draft index i > 0 still holds position i - 1's token. Prefetching it reads
    embedding rows for a sequence that is going away, and the round's other bookkeeping -- the draft
    stats, the accepted length the drafter updates read -- has to see nothing accepted either"""
    bad = StubDecodeJob("bad", fail_in = "receive_sample", fail_at = 1, token = 77, draft = True)
    good = StubDecodeJob("good", token = 9, draft = True)
    generator = make_decode_generator([bad, good], window = 3)
    # Position 0 of the failing job matches its draft, so the walk reaches position 1 and fails there
    generator.iterate_gen([], draft_tokens = torch.tensor([[77, 0], [0, 0]]))
    assert bad.deallocated
    assert 77 not in generator.model.prefetched
    assert 9 in generator.model.prefetched


def test_dflash_round_never_asks_for_an_empty_draft_update():
    """update_kv_from_target sizes its projection from max(lengths), so a round where nothing was
    accepted feeds it an empty tensor. Reachable without any failure at all: one rewound row is
    already a zero. A failed row contributes nothing next to a live one"""
    alone_model = StubDraftModel()
    alone = make_decode_generator(
        [StubDecodeJob("bad", fail_in = "receive_sample", draft = True)], window = 3,
        draft_model = alone_model,
    )
    alone.dflash_draft = True
    alone.iterate_gen([], draft_tokens = torch.zeros((1, 2), dtype = torch.long))
    assert alone_model.kv_updates == []

    mixed_model = StubDraftModel()
    bad = StubDecodeJob("bad", fail_in = "receive_sample", draft = True)
    mixed = make_decode_generator(
        [bad, StubDecodeJob("good", draft = True)], window = 3, draft_model = mixed_model,
    )
    mixed.dflash_draft = True
    mixed.iterate_gen([], draft_tokens = torch.zeros((2, 2), dtype = torch.long))
    assert bad.deallocated
    assert len(mixed_model.kv_updates) == 1
    assert mixed_model.kv_updates[0][0] == 0
    assert mixed_model.kv_updates[0][1] >= 1


def test_mtp_carry_stays_aligned_past_a_failed_job():
    """The MTP walk reads accepted_lengths by position. A failed job has to be skipped without
    consuming the next job's entry, or every carry after it is off by one -- silently, since the
    slice it would read is still in range"""
    bad = StubDecodeJob("bad", fail_in = "receive_sample", fail_at = 1, token = 77, draft = True)
    good = StubDecodeJob("good", token = 9, draft = True)
    draft_model = StubDraftModel()
    generator = make_decode_generator([bad, good], window = 3, draft_model = draft_model)
    generator.mtp_draft = True
    generator.iterate_gen([], draft_tokens = torch.tensor([[77, 0], [0, 0]]))
    assert bad.deallocated
    assert getattr(bad, "mtp_last_hidden", None) is None
    assert getattr(good, "mtp_last_hidden", None) is not None
    assert good.mtp_last_hidden.shape[1] == 1
