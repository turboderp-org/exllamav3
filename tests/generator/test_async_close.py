import asyncio

import pytest
import torch

from exllamav3.generator import async_generator

pytestmark = pytest.mark.nogpu


@pytest.mark.parametrize("during_close", [False, True])
def test_async_job_rejected_after_close_starts(monkeypatch, during_close):
    class IdleGenerator:
        def has_idle_work(self):
            return False

        def enqueue(self, job):
            pytest.fail("A stopped generator received a job")

        def close(self):
            pass

    monkeypatch.setattr(async_generator, "Generator", IdleGenerator)

    async def run():
        generator = async_generator.AsyncGenerator()
        if during_close:
            async with generator.condition:
                closing = asyncio.create_task(generator.close())
                await asyncio.sleep(0)
                with pytest.raises(RuntimeError, match="closed"):
                    async_generator.AsyncJob(generator, input_ids = torch.tensor([[1]]))
            await closing
        else:
            await generator.close()
            with pytest.raises(RuntimeError, match="closed"):
                async_generator.AsyncJob(generator, input_ids = torch.tensor([[1]]))
        assert not generator.jobs

    asyncio.run(run())
