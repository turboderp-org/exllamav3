from __future__ import annotations
from .generator import Generator
from .job import Job
import asyncio
import collections
import concurrent.futures
import logging
import os
import sys
import threading
import time
import torch

logger = logging.getLogger(__name__)

# Sentinel pushed to an AsyncJob's result buffer on cancellation so a consumer parked waiting for results wakes up
# and exits, rather than waiting forever for results that will no longer be produced
_CANCELLED_SENTINEL = object()


def _gpu_thread_enabled(threaded: bool | None = None) -> bool:
    """
    Determine whether AsyncGenerator runs the synchronous Generator on a dedicated worker thread.

    - Explicit ``threaded=True/False`` argument takes precedence.
    - Otherwise reads ``EXL3_ASYNC_GPU_THREAD`` (default ``0``: legacy single-loop mode so existing callers that
      inspect or mutate ``job.job`` synchronously between ``async for`` steps keep identical semantics).
    - Set ``threaded=True`` or ``EXL3_ASYNC_GPU_THREAD=1`` for server workloads so ``Generator.iterate()`` runs
      back-to-back on its own thread while the asyncio event loop serializes and flushes responses concurrently.
    """
    if threaded is not None:
        return bool(threaded)
    return os.environ.get("EXL3_ASYNC_GPU_THREAD", "0").strip().lower() in ("1", "true", "yes", "on")


def _set_future_result(fut: concurrent.futures.Future, result) -> None:
    if fut.done():
        return
    try:
        fut.set_result(result)
    except concurrent.futures.InvalidStateError:
        pass  # Cancelled by the awaiting side in the meantime


def _set_future_exception(fut: concurrent.futures.Future, exc: BaseException) -> None:
    if fut.done():
        return
    try:
        fut.set_exception(exc)
    except concurrent.futures.InvalidStateError:
        pass


class AsyncGenerator:
    """
    Async wrapper for dynamic generator. See definition of Generator.

    When ``threaded=True`` (or ``EXL3_ASYNC_GPU_THREAD=1``), the synchronous ``Generator`` is owned by a single
    dedicated GPU worker thread: enqueue, cancel, iterate, idle work, job mutations, stats queries, and close all
    execute there in submission order, preserving CUDA device/stream affinity and the generator's single-threaded
    invariants. The worker loops ``iterate()`` back-to-back while jobs are active, appends each round's results to
    the owning ``AsyncJob`` buffers, and wakes the event loop once per round (one ``call_soon_threadsafe`` for all
    jobs touched by the round).
    """
    def __init__(self, *args, threaded: bool | None = None, **kwargs):
        self.generator = Generator(*args, **kwargs)
        self.jobs = {}
        self.error = None
        self._closed = False
        self._loop = asyncio.get_running_loop()
        self._loop_thread_id = threading.get_ident()
        self.threaded = _gpu_thread_enabled(threaded)

        if not self.threaded:
            self.condition = asyncio.Condition()
            self.iteration_task = asyncio.create_task(self._run_iteration())
            return

        self.condition = None
        self.iteration_task = None
        self._cv = threading.Condition()
        self._commands = collections.deque()
        self._stop = False
        self._worker_done = False
        self._close_future = None
        self._wake_lock = threading.Lock()
        self._wake_pending = {}  # Insertion-ordered set of AsyncJobs to signal on the loop thread

        # A shorter GIL switch interval lets the GPU thread win the GIL back sooner from response serialization on
        # the event loop thread. Process-wide, so opt-in only.
        switch_ms = os.environ.get("EXL3_GPU_THREAD_SWITCH_INTERVAL_MS", "").strip()
        if switch_ms:
            sys.setswitchinterval(max(1e-5, float(switch_ms) / 1000.0))

        # CUDA device and grad mode are thread-local; replicate what the event loop thread had, which is what
        # iterate() ran under before. Don't initialize CUDA here if nothing has yet.
        device = torch.cuda.current_device() if torch.cuda.is_initialized() else None
        self._thread = threading.Thread(
            target = self._worker_main,
            args = (device, torch.is_grad_enabled()),
            name = "exl3-gpu-worker",
            daemon = True,
        )
        self._thread.start()

    # ------------------------------------------------------------------------------------------------------------
    # Legacy single-loop mode (threaded=False / EXL3_ASYNC_GPU_THREAD=0)

    async def _run_iteration(self):
        try:
            while True:
                # Sleep while there is no async work registered. The condition releases its lock while waiting and
                # is notified by enqueue() or close(), so this background task does not spin between requests.
                async with self.condition:
                    # Wake when the first job arrives or when close() has cancelled the iteration task.
                    # While idle, continue the disk flush in steps (Generator.idle_work). Each step is short, so a
                    # new job waits for at most one step
                    while not (len(self.jobs) > 0 or self.iteration_task.cancelled()):
                        if self.generator.has_idle_work():
                            try:
                                await asyncio.wait_for(self.condition.wait(), timeout = 0.25)
                            except asyncio.TimeoutError:
                                pass
                            if not self.jobs:
                                self.generator.idle_work()
                        else:
                            await self.condition.wait()

                # Drive exactly one synchronous generator step and fan out any returned events to the owning
                # AsyncJob buffers. Missing jobs can happen if a job was cancelled after iterate() started.
                # Delivery must never block: this single task serves every job, so waiting on one stalled
                # consumer (e.g. a disconnected client that stopped draining its buffer) would wedge the whole
                # generator (issue #227).
                results = self.generator.iterate()
                self.deliver_results(results)

                # Yield back to the event loop so result consumers and cancellation requests can run between
                # generator iterations, even if the synchronous generator immediately has more work available.
                await asyncio.sleep(0)

        except asyncio.CancelledError:
            # Silently return on cancel
            return

        except Exception as e:
            logger.exception("AsyncGenerator: generator iteration failed; failing all jobs")
            self._fail_all(e)

    def _fail_all(self, e: Exception):
        # If the generator throws an exception it won't pertain to any one ongoing job, so push it to all of them.
        # The generator is unusable from here on, so record the error and deliver it to any job enqueued later as
        # well, instead of letting those jobs wait forever on a dead loop.
        self.error = e
        # The cache contents are not known to be correct now: the disk tier must not keep them
        disk = getattr(self.generator, "disk_page_cache", None)
        if disk is not None:
            try:
                disk.abort()
            except Exception:
                logger.exception("AsyncGenerator: disk tier abort failed")
        for async_job in self.jobs.values():
            async_job.put_result(e)
        self.jobs.clear()

    def deliver_results(self, results):
        """
        Fan generator results out to the owning AsyncJob buffers. Missing jobs can happen if a job
        was cancelled after iterate() started. Delivery must never block: one loop serves every job,
        so waiting on one stalled consumer would wedge the whole generator (issue #227).
        In threaded mode this runs on the GPU worker thread and wakes the event loop once for the
        whole round.
        """
        jobs = self.jobs
        touched = {}
        for result in results:
            job = result["job"]
            async_job = jobs.get(job)
            if not async_job:
                continue
            if result.get("stage") == "error":
                # Per-job failure contained by Generator.reap_failed_job. The raw exception
                # must go into the buffer as an exception object, not as a result dict:
                # the iterators re-raise buffered exceptions, which the server surfaces as an
                # error for this request. A dict here would instead stream as a clean
                # (empty) completion.
                item = result["error"]
                del jobs[job]
            else:
                item = result
                if result["eos"]:
                    del jobs[job]
            buf = getattr(async_job, "_results", None)
            if buf is not None:
                buf.append(item)
                touched[async_job] = None
            else:
                # Backwards compatibility for stub/custom AsyncJob objects that only expose put_result()
                async_job.put_result(item)
        if touched:
            self._notify_jobs(touched)

    # ------------------------------------------------------------------------------------------------------------
    # Consumer wakeups

    def _notify_jobs(self, async_jobs):
        """Signal consumers whose buffers received results. Thread-safe; coalesces cross-thread wakeups."""
        if threading.get_ident() == self._loop_thread_id:
            for async_job in async_jobs:
                async_job._signal()
            return
        with self._wake_lock:
            schedule = not self._wake_pending
            self._wake_pending.update(dict.fromkeys(async_jobs))
        if schedule:
            try:
                self._loop.call_soon_threadsafe(self._flush_wakes)
            except RuntimeError:
                pass  # Event loop closed; nobody is left to wake

    def _flush_wakes(self):
        with self._wake_lock:
            pending = self._wake_pending
            self._wake_pending = {}
        for async_job in pending:
            async_job._signal()

    # ------------------------------------------------------------------------------------------------------------
    # GPU worker thread

    def _submit(self, fn, future = None, on_closed = None):
        """
        Queue fn to run on the GPU worker thread, in submission order. If the worker has already exited, nothing
        may touch the generator: on_closed (if given) runs here instead and its return value resolves the future,
        otherwise the future fails with RuntimeError.
        """
        with self._cv:
            if not self._worker_done:
                self._commands.append((fn, future))
                self._cv.notify()
                return
        if on_closed is not None:
            r = on_closed()
            if future is not None:
                _set_future_result(future, r)
        elif future is not None:
            _set_future_exception(future, RuntimeError("AsyncGenerator is closed"))

    async def _call(self, fn, on_closed = None):
        future = concurrent.futures.Future()
        self._submit(fn, future, on_closed)
        return await asyncio.wrap_future(future)

    @staticmethod
    def _run_commands(batch):
        for fn, future in batch:
            if future is None:
                try:
                    fn()
                except Exception:
                    logger.exception("AsyncGenerator: GPU worker command failed")
            else:
                try:
                    r = fn()
                except BaseException as e:
                    _set_future_exception(future, e)
                else:
                    _set_future_result(future, r)

    def _worker_main(self, device, grad_enabled):
        try:
            if device is not None:
                torch.cuda.set_device(device)
            torch.set_grad_enabled(grad_enabled)
            self._worker_loop()
        except BaseException as e:
            # Not reachable through generator errors (those are contained in _worker_loop); never leave consumers
            # or awaiting callers hanging if the loop itself breaks
            logger.exception("AsyncGenerator: GPU worker thread crashed")
            if self.error is None:
                self.error = e if isinstance(e, Exception) else RuntimeError(f"GPU worker thread crashed: {e!r}")
            for async_job in self.jobs.values():
                async_job._results.append(self.error)
            self._notify_jobs(list(self.jobs.values()))
            self.jobs.clear()
        finally:
            self._worker_shutdown()

    def _worker_loop(self):
        gen = self.generator
        cv = self._cv
        commands = self._commands
        while True:
            idle = False
            with cv:
                while not commands and not self._stop and not self.jobs:
                    if self.error is None and gen.has_idle_work():
                        # Continue the disk flush in short steps while idle; a new command waits at most one step
                        cv.wait(0.25)
                        if not commands and not self._stop and not self.jobs:
                            idle = True
                            break
                    else:
                        cv.wait()
                batch = list(commands)
                commands.clear()
                stop = self._stop

            if batch:
                self._run_commands(batch)
            if stop:
                return
            if self.error is not None:
                continue

            try:
                if idle:
                    gen.idle_work()
                elif self.jobs:
                    results = gen.iterate()
                    if results:
                        self.deliver_results(results)
                    else:
                        # Nothing produced (e.g. jobs waiting on a tier read): release the GIL briefly instead of
                        # spinning against the event loop thread
                        time.sleep(0)
            except Exception as e:
                logger.exception("AsyncGenerator: generator iteration failed; failing all jobs")
                self._fail_all(e)

    def _worker_shutdown(self):
        # Run whatever was submitted before close (typically cancels), then refuse further commands
        while True:
            with self._cv:
                if not self._commands:
                    self._worker_done = True
                    break
                batch = list(self._commands)
                self._commands.clear()
            self._run_commands(batch)

        # Wake any consumers still parked on job buffers; no more results will be produced
        remaining = list(self.jobs.values())
        for async_job in remaining:
            async_job._results.append(_CANCELLED_SENTINEL)
        self.jobs.clear()
        if remaining:
            self._notify_jobs(remaining)

        # Release what the sync generator holds on the host (recurrent checkpoints, the CPU page cache tier,
        # pinned buffers), on the thread that owns it
        close_exc = None
        if self._stop:
            try:
                self.generator.close()
            except BaseException as e:
                logger.exception("AsyncGenerator: generator close failed")
                close_exc = e
        future = self._close_future
        if future is not None:
            if close_exc is not None:
                _set_future_exception(future, close_exc)
            else:
                _set_future_result(future, None)

    # ------------------------------------------------------------------------------------------------------------
    # Public API

    def enqueue(self, job: AsyncJob):
        if self._closed:
            raise RuntimeError("AsyncGenerator is closed")

        # The generator died on an exception; surface it to the new job's consumer immediately
        if self.error is not None:
            job.put_result(self.error)
            return

        if self.threaded:
            # The generator's own validation (e.g. too long for the cache) runs on the worker; a rejection is
            # delivered to the job's consumer and raised at its first await, like any other generation error
            self._submit(
                lambda: self._enqueue_on_worker(job),
                on_closed = lambda: job.put_result(RuntimeError("AsyncGenerator is closed")),
            )
            return

        # Track the AsyncJob before enqueueing the underlying Job so any immediate generator result has a buffer to
        # land in. The sync generator still owns scheduling and serial assignment.
        assert job.job not in self.jobs
        self.jobs[job.job] = job
        try:
            self.generator.enqueue(job.job)
        except Exception:
            # A rejected job (e.g. too long for the cache) must not stay tracked: it would never produce a
            # result, and a non-empty job map keeps the iteration loop spinning instead of idling
            del self.jobs[job.job]
            raise

        # Condition.notify_all() must run while holding the condition lock, so schedule a tiny coroutine instead of
        # trying to notify directly from this synchronous method.
        asyncio.create_task(self._notify_condition())

    def _enqueue_on_worker(self, job: AsyncJob):
        if self.error is not None:
            job.put_result(self.error)
            return
        if job.job in self.jobs:
            job.put_result(RuntimeError("Job is already enqueued"))
            return
        self.jobs[job.job] = job
        try:
            self.generator.enqueue(job.job)
        except Exception as e:
            # Not tracked: it would never produce a result and would keep the worker iterating
            del self.jobs[job.job]
            job.put_result(e)

    async def _notify_condition(self):
        async with self.condition:
            self.condition.notify_all()

    async def call(self, fn, *args, **kwargs):
        """
        Run fn(*args, **kwargs) on the thread that owns the generator (the GPU worker in threaded mode, inline
        otherwise) and return its result. Use for anything that touches generator state or issues CUDA calls
        from request handlers, e.g. stats queries.
        """
        if not self.threaded:
            return fn(*args, **kwargs)
        return await self._call(lambda: fn(*args, **kwargs))

    async def get_cache_stats(self) -> dict:
        return await self.call(self.generator.get_cache_stats)

    def _job_command(self, async_job: AsyncJob, fn, *args):
        """
        Apply a mutation to a job between generator iterations. Threaded mode: fire-and-forget on the worker,
        ordered with everything else; a failure is logged and ends that job with the exception instead of
        raising here.
        """
        if not self.threaded:
            fn(*args)
            return

        def _run():
            try:
                fn(*args)
            except Exception as e:
                logger.exception("AsyncGenerator: %s failed; failing the job", getattr(fn, "__name__", "job command"))
                if async_job.job in self.jobs:
                    try:
                        if self.error is None:
                            self.generator.cancel(async_job.job)
                    except Exception:
                        logger.exception("AsyncGenerator: cancel after failed job command failed")
                    finally:
                        self.jobs.pop(async_job.job, None)
                        async_job.put_result(e)

        self._submit(_run)

    async def close(self):
        if not self.threaded:
            self._closed = True
            self.iteration_task.cancel()

            # Force a re-check of the condition to unlock the loop
            await self._notify_condition()
            try:
                await self.iteration_task
            except asyncio.CancelledError:
                pass

            # Wake any consumers still parked on job buffers; no more results will be produced
            for async_job in self.jobs.values():
                async_job.put_result(_CANCELLED_SENTINEL)
            self.jobs.clear()

            # Release what the sync generator holds on the host (recurrent checkpoints, the CPU page cache
            # tier, pinned buffers) now: the failed jobs and their tracebacks can keep it reachable for a while
            self.generator.close()
            return

        close_inline = False
        with self._cv:
            if self._close_future is None:
                self._closed = True
                self._stop = True
                self._close_future = concurrent.futures.Future()
                # The worker already exited (it crashed): nobody else will close the generator
                close_inline = self._worker_done
                self._cv.notify()
            future = self._close_future
        if close_inline:
            try:
                self.generator.close()
            except BaseException as e:
                _set_future_exception(future, e)
            else:
                _set_future_result(future, None)
        await asyncio.wrap_future(future)
        await self._loop.run_in_executor(None, self._thread.join)

    async def cancel(self, job: AsyncJob):
        # Remove the underlying Job from the synchronous generator first so no new tokens are produced, then drop
        # the async mapping so any late results from an in-flight iteration are ignored. Finally wake the job's
        # consumer in case it is parked waiting for a result that will never arrive.
        # After a generator exception the sync generator's state is suspect and every job was already delivered
        # the error; don't poke it from consumers' cleanup handlers, or their except/finally blocks can be hit
        # with a second exception.
        # The mapping goes even if the sync generator raises, or the iteration loop would keep spinning on a job
        # that produces nothing
        def _cancel():
            try:
                if self.error is None:
                    self.generator.cancel(job.job)
            finally:
                if job.job in self.jobs:
                    del self.jobs[job.job]
                    job.put_result(_CANCELLED_SENTINEL)

        if not self.threaded:
            _cancel()
            return

        def _cancel_after_close():
            # Worker gone: the generator is closed and every tracked job was already woken
            self.jobs.pop(job.job, None)

        await self._call(_cancel, on_closed = _cancel_after_close)


class AsyncJob:
    """
    Async wrapper for dynamic generator job. See definition of Job.
    """
    def __init__(self, generator: AsyncGenerator, *args: object, **kwargs: object):
        self.generator = generator
        self.job = Job(*args, **kwargs)
        # Unbounded buffer written without blocking (deque appends are thread-safe): the generator must never wait
        # on a consumer that stopped draining. Growth is paced by the sync generator's own token rate and ends when
        # the job completes or is cancelled, which is the frontend's responsibility on client disconnect.
        self._results = collections.deque()
        self._waiter = None
        self.cancelled = False
        self.generator.enqueue(self)

    def put_result(self, result):
        self._results.append(result)
        self.generator._notify_jobs((self,))

    def _signal(self):
        waiter = self._waiter
        if waiter is not None:
            self._waiter = None
            if not waiter.done():
                waiter.set_result(None)

    async def _wait(self):
        # Only called with an empty buffer. Wakeups are scheduled on the loop thread after the append, so one that
        # lands after the emptiness check still finds this waiter.
        waiter = self.generator._loop.create_future()
        self._waiter = waiter
        try:
            await waiter
        finally:
            if self._waiter is waiter:
                self._waiter = None

    async def __aiter__(self):
        results = self._results
        while True:
            # cancel() sets this flag after removing the job from the generator; the iterator exits cleanly instead
            # of waiting forever for an EOS event that will no longer be produced.
            if self.cancelled:
                break

            # Results are pushed by the generator loop. Exceptions are broadcast to all buffers if the shared
            # generator fails, so consuming code sees the error at the await point. The sentinel wakes this
            # iterator when the job is cancelled from another task while parked here.
            if not results:
                await self._wait()
                continue
            result = results.popleft()
            if result is _CANCELLED_SENTINEL:
                break
            if isinstance(result, Exception):
                raise result
            yield result
            if result["eos"]:
                break

    async def iter_batches(self):
        """
        Like iterating the job, but yields lists holding every result available at once (typically all tokens
        of one generator round), so consumers can process and flush a round in one go. Results that precede an
        exception or the cancellation sentinel are yielded first; a batch ends at the EOS result.
        """
        results = self._results
        while True:
            if self.cancelled:
                return
            if not results:
                await self._wait()
                continue
            batch = []
            while results:
                result = results.popleft()
                if result is _CANCELLED_SENTINEL:
                    if batch:
                        yield batch
                    return
                if isinstance(result, Exception):
                    if batch:
                        results.appendleft(result)
                        break
                    raise result
                batch.append(result)
                if result["eos"]:
                    yield batch
                    return
            yield batch

    def constrain_output_now(self, output: str | torch.Tensor):
        """
        Inject a fixed token string into the job's output stream; see Job.constrain_output_now. Safe to
        call from any coroutine on the generator's event loop. Note that tokens already sampled by the
        generator but still buffered for this consumer precede the injection in the stream.
        """
        self.generator._job_command(self, self.job.constrain_output_now, output)

    def set_sampler(self, sampler):
        """
        Replace the sampler mid-generation; see Job.set_sampler. Safe to call from any coroutine on the
        generator's event loop, including the body of an `async for` over this job. Results already buffered
        for this consumer were sampled before the change.
        """
        self.generator._job_command(self, self.job.set_sampler, sampler)

    def set_filters(self, filters):
        """
        Replace the filters mid-generation; see Job.set_filters and set_sampler above.
        """
        self.generator._job_command(self, self.job.set_filters, filters)

    def set_banned_strings(self, banned_strings):
        """
        Replace the banned strings mid-generation; see Job.set_banned_strings and set_sampler above.
        """
        self.generator._job_command(self, self.job.set_banned_strings, banned_strings)

    async def cancel(self):
        # Delegate cancellation to the wrapper so it can update both the sync generator queue and the async job map,
        # then mark this iterator as closed for any current or future consumers.
        await self.generator.cancel(self)
        self.cancelled = True
        self._signal()
