"""
Checkpoints of recurrent states in the middle of a page: at the end of a job's output, for a prompt that continues it, and
where a prompt parts from two earlier ones. Real Job and PageTable logic with testlib.generator's stub.
"""

import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.job import Job
from test_cache_salt import _FakeRecurrentCache as FakeRecurrentCache, _StubGenerator as StubGenerator

pytestmark = pytest.mark.nogpu


class _State:
    """A state that can't go back. It is always where its job is"""
    target = draft = None
    checkpoint_size = 1024
    stash_by_rollback = False

    def __init__(self, job):
        self.job = job

    @property
    def position(self):
        return self.job.sequences[0].kv_position

    def settled_at(self, position):
        return self.position == position

    def stash(self):
        return {"position": self.position, "checkpoint_size": self.checkpoint_size}

    def free(self):
        pass


class _RecurrentCache(FakeRecurrentCache):
    max_size = 1 << 30

    def put(self, phash, state, owner = None):
        self.stash(phash, state.stash())


class _Generator(StubGenerator):
    rolling_checkpoint = True
    recurrent_checkpoint_interval_pp = 32768

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.recurrent_cache = _RecurrentCache()

    def new_recurrent_state(self):
        return _State(self.job)

    def recurrent_state_from_stashed(self, stashed, position):
        assert stashed["position"] == position
        return _State(self.job)

    def run(self, prompt, output = ()):
        """A whole job. Returns the (start, length) of its prompt passes"""
        self.model.prefill_calls.clear()
        job = self.job = Job(input_ids = torch.tensor([prompt]), max_new_tokens = 64)
        job.prepare_for_queue(self, self.next_serial())
        job.allocate_pages()
        self.pagetable.validate_pagetable([job])
        self.prefill_all(job)
        for token in output:
            self.decode_one_token(job, token)
        self.assert_job_kv_owned_by_self(job)
        job.commit_recurrent_checkpoint()
        job.deallocate_pages()
        self.pagetable.validate_pagetable([])
        return [(start, length) for start, length, _ in self.model.prefill_calls]


SYSTEM = list(range(1000, 1000 + 2 * PAGE_SIZE + 100))      # ends within the third page
ANSWER = list(range(5000, 5040))


def user(k):
    return list(range(2000 + 100 * k, 2000 + 100 * k + 20))


def test_follow_up_continues_at_the_end_of_the_output():
    gen = _Generator()
    first = SYSTEM + user(0)
    gen.run(first, ANSWER)
    # The last token of an output is sampled but not run, and the prompt's last one is left to the first decode step
    follow_up = first + ANSWER + user(1)
    end = len(first) + len(ANSWER) - 1
    assert gen.run(follow_up, ANSWER) == [(end, len(follow_up) - 1 - end)]
    # The page of the first output is still there for another one
    assert gen.run(first + ANSWER + user(2)) == [(end, len(follow_up) - 1 - end)]
    assert gen.pagetable.audit_recurrent_sync(gen.recurrent_cache)["stashes_stranded"] == 0


def test_changed_output_resumes_at_the_page_boundary():
    gen = _Generator()
    first = SYSTEM + user(0)
    gen.run(first, ANSWER)
    prompt = first + ANSWER[:-10] + user(1)
    assert gen.run(prompt) == [(2 * PAGE_SIZE, len(prompt) - 1 - 2 * PAGE_SIZE)]


def test_page_boundary_gets_a_checkpoint_once_it_is_a_page_on():
    gen = _Generator()
    first = SYSTEM + user(0)
    gen.run(first, ANSWER)
    end = len(first) + len(ANSWER) - 1
    last_page = 3 * PAGE_SIZE
    # Less than a page on, the prompt goes in one pass
    n = last_page + 50
    prompt = first + ANSWER + list(range(6000, 6000 + n + 1 - len(first + ANSWER)))
    assert gen.run(prompt) == [(end, n - end)]
    # At a page or more, the boundary gets its own
    gen = _Generator()
    gen.run(first, ANSWER)
    n = last_page + PAGE_SIZE + 50
    prompt = first + ANSWER + list(range(6000, 6000 + n + 1 - len(first + ANSWER)))
    assert gen.run(prompt) == [(end, n - 50 - end), (n - 50, 50)]


def test_page_taken_by_another_job():
    gen = _Generator(max_pages = 6)
    first = SYSTEM + user(0)
    gen.run(first, ANSWER)
    gen.run(list(range(8000, 8000 + 4 * PAGE_SIZE)))
    # Its checkpoint can't be used any more, and nothing goes wrong
    assert gen.pagetable.audit_recurrent_sync(gen.recurrent_cache)["stashes_stranded"] == 1
    assert gen.run(first + ANSWER + user(1))[0][0] % PAGE_SIZE == 0


def test_checkpoint_where_prompts_part():
    gen = _Generator()
    boundary, branch, n = 2 * PAGE_SIZE, len(SYSTEM), len(SYSTEM) + 19
    gen.run(SYSTEM + user(0), ANSWER)
    # One earlier prompt says little about the others
    assert gen.run(SYSTEM + user(1), ANSWER) == [(boundary, n - boundary)]
    assert gen.run(SYSTEM + user(2), ANSWER) == [(boundary, branch - boundary), (branch, n - branch)]
    for k in range(3, 6):
        assert gen.run(SYSTEM + user(k), ANSWER) == [(branch, n - branch)]


def test_no_pass_for_a_checkpoint_a_few_tokens_on():
    gen = _Generator()
    system = SYSTEM[:2 * PAGE_SIZE + 10]
    for k in range(4):
        passes = gen.run(system + user(k), ANSWER)
    assert passes == [(2 * PAGE_SIZE, 29)]
    # Nor for the one at the last page boundary
    first = SYSTEM[:2 * PAGE_SIZE - 50] + user(0)
    gen.run(first, ANSWER[:21])
    end = len(first) + 20
    assert end == 2 * PAGE_SIZE - 10
    assert gen.run(first + ANSWER[:21] + user(1)) == [(end, 20)]
