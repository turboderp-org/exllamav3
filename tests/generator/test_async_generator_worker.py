"""CPU-only unit tests for AsyncGenerator's dedicated GPU worker thread and AsyncJob.iter_batches()."""
from __future__ import annotations

import asyncio
import importlib.util
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock


def _load_async_generator_module():
    """Import exllamav3.generator.async_generator without requiring a CUDA build of exllamav3_ext."""
    try:
        import exllamav3.generator.async_generator as mod
        return mod
    except Exception:
        pass

    repo_root = Path(__file__).resolve().parents[2]
    src_path = repo_root / "exllamav3" / "generator" / "async_generator.py"

    # Provide lightweight stub modules so tests run cleanly on CPU-only CI without exllamav3_ext
    pkg_root = types.ModuleType("exllamav3")
    pkg_root.__path__ = [str(repo_root / "exllamav3")]
    pkg_gen = types.ModuleType("exllamav3.generator")
    pkg_gen.__path__ = [str(repo_root / "exllamav3" / "generator")]
    mod_generator = types.ModuleType("exllamav3.generator.generator")
    mod_job = types.ModuleType("exllamav3.generator.job")

    class _Placeholder:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    mod_generator.Generator = _Placeholder
    mod_job.Job = _Placeholder

    fake_torch = sys.modules.get("torch")
    if fake_torch is None:
        fake_torch = types.ModuleType("torch")
        fake_cuda = types.SimpleNamespace(
            is_initialized=lambda: False,
            current_device=lambda: 0,
            set_device=lambda _d: None,
        )
        fake_torch.cuda = fake_cuda
        fake_torch.is_grad_enabled = lambda: False
        fake_torch.set_grad_enabled = lambda _b: None
        fake_torch.Tensor = object

    injected = {
        "exllamav3": pkg_root,
        "exllamav3.generator": pkg_gen,
        "exllamav3.generator.generator": mod_generator,
        "exllamav3.generator.job": mod_job,
        "torch": fake_torch,
    }
    saved = {k: sys.modules.get(k) for k in injected}
    try:
        for k, v in injected.items():
            if k not in sys.modules:
                sys.modules[k] = v
        spec = importlib.util.spec_from_file_location("exllamav3.generator.async_generator", src_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["exllamav3.generator.async_generator"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None and k != "exllamav3.generator.async_generator":
                sys.modules.pop(k, None)


ag = _load_async_generator_module()


class FakeJob:
    def __init__(self, *, steps: int = 4, tokens_per_step: int = 3, fail_at: int | None = None, reject: bool = False):
        self.steps = steps
        self.tokens_per_step = tokens_per_step
        self.fail_at = fail_at
        self.reject = reject
        self.done_steps = 0
        self.mutations: list[tuple[str, object, int]] = []
        self.fail_setter = False

    def constrain_output_now(self, output):
        if self.fail_setter:
            raise ValueError("setter failure")
        self.mutations.append(("constrain", output, threading.get_ident()))

    def set_sampler(self, sampler):
        if self.fail_setter:
            raise ValueError("setter failure")
        self.mutations.append(("sampler", sampler, threading.get_ident()))

    def set_filters(self, filters):
        self.mutations.append(("filters", filters, threading.get_ident()))

    def set_banned_strings(self, banned):
        self.mutations.append(("banned", banned, threading.get_ident()))


class FakeDiskCache:
    def __init__(self):
        self.aborted = False

    def abort(self):
        self.aborted = True


class FakeGenerator:
    def __init__(self, *, step_sleep: float = 0.0, fatal_at: int | None = None, idle_steps: int = 0):
        self.step_sleep = step_sleep
        self.fatal_at = fatal_at
        self.idle_steps = idle_steps
        self.idle_calls = 0
        self.active: list[FakeJob] = []
        self.closed = False
        self.close_thread_id: int | None = None
        self.iterate_thread_ids: set[int] = set()
        self.enqueue_thread_ids: set[int] = set()
        self.cancel_thread_ids: set[int] = set()
        self.rounds = 0
        self.disk_page_cache = FakeDiskCache()
        self.cache_stats = {"free_pages": 42}

    def enqueue(self, job: FakeJob):
        self.enqueue_thread_ids.add(threading.get_ident())
        if job.reject:
            raise ValueError("prompt exceeds cache size")
        self.active.append(job)

    def cancel(self, job: FakeJob):
        self.cancel_thread_ids.add(threading.get_ident())
        if job in self.active:
            self.active.remove(job)

    def has_idle_work(self) -> bool:
        return self.idle_calls < self.idle_steps

    def idle_work(self):
        self.idle_calls += 1

    def get_cache_stats(self) -> dict:
        return {"thread": threading.get_ident(), **self.cache_stats}

    def close(self):
        self.closed = True
        self.close_thread_id = threading.get_ident()

    def iterate(self):
        self.iterate_thread_ids.add(threading.get_ident())
        self.rounds += 1
        if self.step_sleep > 0:
            time.sleep(self.step_sleep)
        if self.fatal_at is not None and self.rounds >= self.fatal_at:
            raise RuntimeError("fatal generator error")
        out = []
        finished = []
        for job in list(self.active):
            job.done_steps += 1
            if job.fail_at is not None and job.done_steps == job.fail_at:
                out.append({
                    "job": job,
                    "stage": "error",
                    "eos": True,
                    "error": RuntimeError(f"per-job error at step {job.done_steps}"),
                })
                finished.append(job)
                continue
            is_last = job.done_steps >= job.steps
            for i in range(job.tokens_per_step):
                eos = is_last and (i == job.tokens_per_step - 1)
                out.append({
                    "job": job,
                    "stage": "streaming",
                    "text": f"t{job.done_steps}_{i}",
                    "eos": eos,
                })
            if is_last:
                finished.append(job)
        for job in finished:
            if job in self.active:
                self.active.remove(job)
        return out


class TestAsyncGeneratorWorker(unittest.TestCase):
    def test_concurrent_streaming_and_iter_batches(self):
        for threaded in (False, True):
            with self.subTest(threaded=threaded):
                async def _run():
                    with mock.patch.object(ag, "Generator", FakeGenerator), mock.patch.object(ag, "Job", FakeJob):
                        agen = ag.AsyncGenerator(threaded=threaded)
                        try:
                            self.assertIs(agen.threaded, threaded)
                            jobs_iter = [ag.AsyncJob(agen, steps=4, tokens_per_step=3) for _ in range(5)]
                            jobs_batch = [ag.AsyncJob(agen, steps=4, tokens_per_step=3) for _ in range(5)]

                            async def consume_iter(aj):
                                return [r["text"] async for r in aj]

                            async def consume_batch(aj):
                                batches = []
                                async for b in aj.iter_batches():
                                    batches.append([r["text"] for r in b])
                                return batches

                            res_iter, res_batch = await asyncio.gather(
                                asyncio.gather(*(consume_iter(j) for j in jobs_iter)),
                                asyncio.gather(*(consume_batch(j) for j in jobs_batch)),
                            )

                            expected = [f"t{s}_{i}" for s in range(1, 5) for i in range(3)]
                            for toks in res_iter:
                                self.assertEqual(toks, expected)
                            for batches in res_batch:
                                flat = [t for b in batches for t in b]
                                self.assertEqual(flat, expected)
                                self.assertLess(len(batches), len(expected))

                            stats = await agen.get_cache_stats()
                            self.assertEqual(stats["free_pages"], 42)

                            gen: FakeGenerator = agen.generator
                            if threaded:
                                all_tids = gen.iterate_thread_ids | gen.enqueue_thread_ids | {stats["thread"]}
                                self.assertEqual(len(all_tids), 1)
                                self.assertNotEqual(next(iter(all_tids)), threading.get_ident())
                        finally:
                            await agen.close()
                        self.assertTrue(agen.generator.closed)
                        with self.assertRaisesRegex(RuntimeError, "closed"):
                            ag.AsyncJob(agen, steps=1)

                asyncio.run(_run())

    def test_per_job_error_containment_and_fatal_broadcast(self):
        for threaded in (False, True):
            with self.subTest(threaded=threaded):
                async def _run():
                    with mock.patch.object(ag, "Generator", FakeGenerator), mock.patch.object(ag, "Job", FakeJob):
                        agen = ag.AsyncGenerator(threaded=threaded)
                        try:
                            bad = ag.AsyncJob(agen, steps=5, tokens_per_step=2, fail_at=2)
                            good = ag.AsyncJob(agen, steps=4, tokens_per_step=2)

                            async def drain_batch(aj):
                                seen = []
                                async for b in aj.iter_batches():
                                    seen.extend(r["text"] for r in b)
                                return seen

                            good_task = asyncio.create_task(drain_batch(good))
                            seen_before_err = []
                            with self.assertRaisesRegex(RuntimeError, "per-job error"):
                                async for b in bad.iter_batches():
                                    seen_before_err.extend(r["text"] for r in b)
                            self.assertEqual(seen_before_err, ["t1_0", "t1_1"])
                            self.assertEqual(len(await good_task), 8)
                        finally:
                            await agen.close()

                        agen2 = ag.AsyncGenerator(threaded=threaded, fatal_at=2)
                        try:
                            j1 = ag.AsyncJob(agen2, steps=5, tokens_per_step=1)
                            j2 = ag.AsyncJob(agen2, steps=5, tokens_per_step=1)
                            for j in (j1, j2):
                                with self.assertRaisesRegex(RuntimeError, "fatal generator error"):
                                    async for _ in j:
                                        pass
                            self.assertTrue(agen2.generator.disk_page_cache.aborted)
                            late = ag.AsyncJob(agen2, steps=1, tokens_per_step=1)
                            with self.assertRaisesRegex(RuntimeError, "fatal generator error"):
                                async for _ in late:
                                    pass
                        finally:
                            await agen2.close()

                asyncio.run(_run())

    def test_cancel_and_setter_ordering(self):
        for threaded in (False, True):
            with self.subTest(threaded=threaded):
                async def _run():
                    with mock.patch.object(ag, "Generator", FakeGenerator), mock.patch.object(ag, "Job", FakeJob):
                        agen = ag.AsyncGenerator(threaded=threaded, step_sleep=0.005)
                        try:
                            j = ag.AsyncJob(agen, steps=20, tokens_per_step=2)
                            j.set_sampler("s1")
                            j.set_filters(["f1"])
                            j.set_banned_strings(["b1"])
                            j.constrain_output_now("ok")

                            got = 0
                            async for b in j.iter_batches():
                                got += len(b)
                                if got >= 2:
                                    await j.cancel()
                                    break
                            self.assertTrue(j.cancelled)
                            names = [m[0] for m in j.job.mutations]
                            self.assertEqual(names, ["sampler", "filters", "banned", "constrain"])
                        finally:
                            await agen.close()

                asyncio.run(_run())

    def test_deliver_results_stub_compat(self):
        """Preserve compatibility with tests/generator/test_failure_containment.py StubAsyncJob."""
        job = object()
        delivered = []

        class StubAsyncJob:
            def put_result(self, result):
                delivered.append(result)

        wrapper = ag.AsyncGenerator.__new__(ag.AsyncGenerator)
        wrapper.jobs = {job: StubAsyncJob()}
        err = RuntimeError("boom")
        wrapper.deliver_results([{"job": job, "stage": "error", "eos": True, "error": err}])
        self.assertEqual(delivered, [err])
        self.assertNotIn(job, wrapper.jobs)

    def test_threaded_overlaps_event_loop_work(self):
        """Verify threaded mode overlaps CPU-bound event-loop serialization with generator.iterate()."""
        async def _bench(threaded: bool) -> float:
            with mock.patch.object(ag, "Generator", FakeGenerator), mock.patch.object(ag, "Job", FakeJob):
                agen = ag.AsyncGenerator(threaded=threaded, step_sleep=0.004)
                try:
                    t0 = time.perf_counter()
                    jobs = [ag.AsyncJob(agen, steps=15, tokens_per_step=4) for _ in range(10)]

                    async def client(aj):
                        count = 0
                        async for batch in aj.iter_batches():
                            count += len(batch)
                            busy_until = time.perf_counter() + 0.0004
                            while time.perf_counter() < busy_until:
                                pass
                        return count

                    counts = await asyncio.gather(*(client(j) for j in jobs))
                    self.assertTrue(all(c == 60 for c in counts))
                    return time.perf_counter() - t0
                finally:
                    await agen.close()

        t_legacy = asyncio.run(_bench(False))
        t_threaded = asyncio.run(_bench(True))
        self.assertLess(t_threaded, t_legacy)


if __name__ == "__main__":
    unittest.main(verbosity=2)
