from __future__ import annotations
from .generator import Generator
from .job import Job
import asyncio
import concurrent.futures
import threading
import torch

_CANCELLED_SENTINEL = object()

class AsyncGenerator:
    """
    Async wrapper for dynamic generator. Drives sync Generator.iterate() and idle_work()
    on a dedicated single worker thread so long prefill chunks never stall the asyncio
    event loop (keeping /v1/status, /ui/status.html, and cancellation responsive).
    """
    def __init__(self, *args, **kwargs):
        self.generator = Generator(*args, **kwargs)
        self.jobs = {}
        self.error = None
        self.condition = asyncio.Condition()
        self._gen_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending_enqueues = []
        self._pending_cancels = []
        self._loop = None
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers = 1,
            thread_name_prefix = "exl3-gen",
        )
        self.iteration_task = asyncio.create_task(self._run_iteration())

    def _pop_pending(self):
        with self._pending_lock:
            cancels = self._pending_cancels
            self._pending_cancels = []
            enqs = self._pending_enqueues
            self._pending_enqueues = []
        return cancels, enqs

    def _has_pending(self) -> bool:
        with self._pending_lock:
            return bool(self._pending_enqueues or self._pending_cancels)

    def _finish_failed_enqueue_on_loop(self, async_job, err):
        self.jobs.pop(async_job.job, None)
        if err is not None:
            async_job.put_result(err)

    def _drain_pending_locked(self, from_worker: bool = False):
        cancels, enqs = self._pop_pending()
        # Apply queued cancellations before enqueues so freed pages are reusable immediately
        for j in cancels:
            try:
                self.generator.cancel(j)
            except Exception:
                pass
        for async_job in enqs:
            if async_job.cancelled:
                if from_worker and self._loop is not None:
                    self._loop.call_soon_threadsafe(self._finish_failed_enqueue_on_loop, async_job, None)
                else:
                    self.jobs.pop(async_job.job, None)
                continue
            try:
                self.generator.enqueue(async_job.job)
            except Exception as e:
                if from_worker and self._loop is not None:
                    self._loop.call_soon_threadsafe(self._finish_failed_enqueue_on_loop, async_job, e)
                else:
                    self.jobs.pop(async_job.job, None)
                    async_job.put_result(e)

    def _step_iterate(self):
        with self._gen_lock:
            self._drain_pending_locked(from_worker = True)
            if not self.generator.num_remaining_jobs():
                return []
            return self.generator.iterate()

    def _step_idle_work(self):
        with self._gen_lock:
            if self._has_pending() or self.generator.num_remaining_jobs():
                return
            self.generator.idle_work()

    async def _run_iteration(self):
        loop = asyncio.get_running_loop()
        self._loop = loop
        try:
            while True:
                async with self.condition:
                    while not (len(self.jobs) > 0 or self._has_pending() or self.iteration_task.cancelled()):
                        if self.generator.has_idle_work():
                            try:
                                await asyncio.wait_for(self.condition.wait(), timeout = 0.25)
                            except asyncio.TimeoutError:
                                pass
                            if not self.jobs and not self._has_pending():
                                await loop.run_in_executor(self._executor, self._step_idle_work)
                        else:
                            await self.condition.wait()

                results = await loop.run_in_executor(self._executor, self._step_iterate)
                if results:
                    self.deliver_results(results)

                await asyncio.sleep(0)

        except asyncio.CancelledError:
            return

        except Exception as e:
            self.error = e
            disk = getattr(self.generator, "disk_page_cache", None)
            if disk is not None:
                disk.abort()
            for async_job in list(self.jobs.values()):
                async_job.put_result(e)
            self.jobs.clear()
            self._pop_pending()

    def deliver_results(self, results):
        for result in results:
            job = result["job"]
            async_job = self.jobs.get(job)
            if not async_job:
                continue
            if result.get("stage") == "error":
                async_job.put_result(result["error"])
                del self.jobs[job]
                continue
            async_job.put_result(result)
            if result["eos"]:
                del self.jobs[job]

    def enqueue(self, job: AsyncJob):
        if self.error is not None:
            job.put_result(self.error)
            return

        assert job.job not in self.jobs
        self.jobs[job.job] = job
        # Non-blocking enqueue: if the worker thread is busy in a long prefill chunk,
        # queue for the next worker turn instead of blocking the asyncio event loop.
        if self._gen_lock.acquire(blocking = False):
            try:
                self._drain_pending_locked()
                self.generator.enqueue(job.job)
            except Exception:
                self.jobs.pop(job.job, None)
                raise
            finally:
                self._gen_lock.release()
        else:
            with self._pending_lock:
                self._pending_enqueues.append(job)

        asyncio.create_task(self._notify_condition())

    async def _notify_condition(self):
        async with self.condition:
            self.condition.notify_all()

    async def close(self):
        self.iteration_task.cancel()
        await self._notify_condition()
        try:
            await self.iteration_task
        except asyncio.CancelledError:
            pass

        for async_job in list(self.jobs.values()):
            async_job.put_result(_CANCELLED_SENTINEL)
        self.jobs.clear()
        self._pop_pending()

        loop = asyncio.get_running_loop()
        def _do_close():
            with self._gen_lock:
                self.generator.close()
        await loop.run_in_executor(self._executor, _do_close)
        self._executor.shutdown(wait = False)

    async def cancel(self, job: AsyncJob):
        try:
            if self.error is None:
                if self._gen_lock.acquire(blocking = False):
                    try:
                        self.generator.cancel(job.job)
                    finally:
                        self._gen_lock.release()
                else:
                    with self._pending_lock:
                        self._pending_cancels.append(job.job)
        finally:
            if job.job in self.jobs:
                del self.jobs[job.job]
                job.put_result(_CANCELLED_SENTINEL)


class AsyncJob:
    """
    Async wrapper for dynamic generator job. See definition of Job.
    """
    def __init__(self, generator: AsyncGenerator, *args: object, **kwargs: object):
        self.generator = generator
        self.job = Job(*args, **kwargs)
        self.queue = asyncio.Queue()
        self.generator.enqueue(self)
        self.cancelled = False

    def put_result(self, result):
        self.queue.put_nowait(result)

    async def __aiter__(self):
        while True:
            if self.cancelled:
                break
            result = await self.queue.get()
            if result is _CANCELLED_SENTINEL:
                break
            if isinstance(result, Exception):
                raise result
            yield result
            if result["eos"]:
                break

    def constrain_output_now(self, output: str | torch.Tensor):
        self.job.constrain_output_now(output)

    def set_sampler(self, sampler):
        self.job.set_sampler(sampler)

    def set_filters(self, filters):
        self.job.set_filters(filters)

    def set_banned_strings(self, banned_strings):
        self.job.set_banned_strings(banned_strings)

    async def cancel(self):
        await self.generator.cancel(self)
        self.cancelled = True
