"""
A closed connection reaches AsyncJob.cancel() only after several passes of the event loop: the socket event, the
server's disconnect handling, the consumer's own check. AsyncGenerator runs one generator step between passes, and a
prefill chunk can take seconds at a long context, so with a single pass per chunk the job of a client that left would
read as many more chunks. A step that only ingested a prompt is therefore followed by PREFILL_YIELDS passes, and a
step that streamed tokens still by one.

No GPU or model is required: the synchronous Generator and Job are stubs.
"""

import asyncio

import pytest

from exllamav3.generator import async_generator
from exllamav3.generator.async_generator import AsyncGenerator, AsyncJob

pytestmark = pytest.mark.nogpu

# Passes a server on uvicorn and sse_starlette needs to go from a closed socket to the cancel, with some to spare
HOPS = 6


class StubGenerator:
    def __init__(self, stage):
        self.stage = stage
        self.jobs = []
        self.steps = 0

    def has_idle_work(self):
        return False

    def enqueue(self, job):
        self.jobs.append(job)

    def cancel(self, job):
        self.jobs.remove(job)

    def close(self):
        pass

    def iterate(self):
        self.steps += 1
        return [{"job": job, "stage": self.stage, "eos": False} for job in self.jobs]


class StubJob:
    pass


def steps_before_cancel(monkeypatch, stage):
    """Generator steps that still run while a cancel takes HOPS passes of the event loop to arrive"""
    monkeypatch.setattr(async_generator, "Generator", StubGenerator)
    monkeypatch.setattr(async_generator, "Job", StubJob)

    async def main():
        agen = AsyncGenerator(stage)
        job = AsyncJob(agen)
        await anext(aiter(job))
        seen = agen.generator.steps
        for _ in range(HOPS):
            await asyncio.sleep(0)
        await job.cancel()
        steps = agen.generator.steps - seen
        await agen.close()
        return steps

    return asyncio.run(main())


def test_cancel_arrives_before_the_next_prefill_chunks(monkeypatch):
    assert steps_before_cancel(monkeypatch, "prefill") <= 1


def test_streaming_steps_are_still_followed_by_one_pass(monkeypatch):
    assert steps_before_cancel(monkeypatch, "streaming") == HOPS
