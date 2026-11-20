"""EngineWorker: one thread owns the generator and serves queued jobs in order."""

import asyncio
from dataclasses import replace
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from engine.generator import GenerationParams
from engine.sampler import sample as real_sample
from engine.worker import EngineWorker, Job, QueueFull

from tiny_model import build_tiny_model, make_generator

GREEDY5 = GenerationParams(max_new_tokens=5, temperature=0)


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.cfg, cls.model = build_tiny_model(cls.directory.name)

    def setUp(self):
        self.gen = make_generator(self.cfg, self.model)
        self.worker = self.start_worker()

    def start_worker(self, **kwargs) -> EngineWorker:
        worker = EngineWorker(self.gen, **kwargs)
        worker.start()
        self.addCleanup(worker.stop)
        return worker

    def make_job(self, prompt="2 7 3", params=GREEDY5) -> Job:
        return Job(prompt=prompt, params=params,
                   loop=asyncio.get_running_loop(), out=asyncio.Queue())

    async def collect(self, job: Job) -> list[tuple]:
        events = []
        while True:
            event = await asyncio.wait_for(job.out.get(), timeout=10)
            events.append(event)
            if event[0] in ("done", "error"):
                return events

    async def run_job(self, prompt="2 7 3", params=GREEDY5, worker=None) -> list[tuple]:
        job = self.make_job(prompt, params)
        (worker or self.worker).submit(job)
        return await self.collect(job)

    def gate_forward(self):
        """Block the model inside forward() until the returned gate is set."""
        gate, started = threading.Event(), threading.Event()
        calls = []
        forward = self.model.forward

        def blocking(tokens, cache=None):
            calls.append(list(tokens))
            started.set()
            gate.wait(10)
            return forward(tokens, cache)

        patcher = patch.object(self.model, "forward", side_effect=blocking)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(gate.set)
        return gate, started, calls

    async def test_streams_tokens_then_length_done(self):
        events = await self.run_job()
        expected = list(self.gen.generate("2 7 3", GREEDY5))
        self.assertEqual([e[1] for e in events[:-1]], expected)
        self.assertTrue(all(e[0] == "token" for e in events[:-1]))
        kind, done = events[-1]
        self.assertEqual(kind, "done")
        self.assertEqual(done["finish_reason"], "length")
        self.assertEqual(done["completion_tokens"], 5)
        self.assertGreaterEqual(done["queue_ms"], 0)
        self.assertGreaterEqual(done["service_ms"], 0)

    async def test_eos_gives_stop(self):
        with patch("engine.generator.sample", side_effect=[3, -1]):
            events = await self.run_job()
        self.assertEqual(events[:-1], [("token", 3)])
        self.assertEqual(events[-1][1]["finish_reason"], "stop")
        self.assertEqual(events[-1][1]["completion_tokens"], 1)

    async def test_value_error_is_400_and_worker_survives(self):
        events = await self.run_job("   ")
        self.assertEqual(events, [("error", {"status": 400, "message": "prompt encoded to zero tokens"})])
        self.assertEqual((await self.run_job())[-1][0], "done")

    async def test_unexpected_exception_is_500_and_worker_survives(self):
        with patch.object(self.model, "forward", side_effect=RuntimeError("boom")), \
                self.assertLogs("engine.worker", level="ERROR"):
            events = await self.run_job()
        self.assertEqual(events, [("error", {"status": 500, "message": "internal error"})])
        self.assertEqual((await self.run_job())[-1][0], "done")

    async def test_cancel_mid_generation(self):
        job = self.make_job(params=replace(GREEDY5, max_new_tokens=20))
        calls = 0

        def cancelling_sample(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                job.cancel.set()
            return real_sample(*args, **kwargs)

        with patch("engine.generator.sample", side_effect=cancelling_sample):
            self.worker.submit(job)
            events = await self.collect(job)
        done = events[-1][1]
        self.assertEqual(done["finish_reason"], "cancelled")
        self.assertLess(done["completion_tokens"], 20)
        self.assertEqual(done["completion_tokens"], len(events) - 1)

    async def test_cancelled_while_queued_is_skipped(self):
        gate, _, calls = self.gate_forward()
        a = self.make_job(params=replace(GREEDY5, max_new_tokens=2))
        b = self.make_job(prompt="5 1")
        b.cancel.set()
        self.worker.submit(a)
        self.worker.submit(b)
        gate.set()
        self.assertEqual((await self.collect(a))[-1][1]["finish_reason"], "length")
        b_events = await self.collect(b)
        self.assertEqual(len(b_events), 1)
        self.assertEqual(b_events[0][1]["finish_reason"], "cancelled")
        self.assertEqual(b_events[0][1]["completion_tokens"], 0)
        self.assertNotIn([5, 1], calls)
        self.assertEqual(len(calls), 2)  # A's prefill + one decode step

    async def test_queue_full(self):
        worker = self.start_worker(max_queue=1)
        gate, started, _ = self.gate_forward()
        jobs = [self.make_job(params=replace(GREEDY5, max_new_tokens=1)) for _ in range(3)]
        worker.submit(jobs[0])
        self.assertTrue(await asyncio.to_thread(started.wait, 10))
        worker.submit(jobs[1])
        self.assertEqual(worker.queue_depth, 1)
        with self.assertRaises(QueueFull):
            worker.submit(jobs[2])
        gate.set()
        for job in jobs[:2]:
            self.assertEqual((await self.collect(job))[-1][0], "done")

    async def test_jobs_never_interleave(self):
        log = []
        generate = self.gen.generate

        def logged(prompt, params, **kwargs):
            log.append(("start", prompt))
            try:
                yield from generate(prompt, params, **kwargs)
            finally:
                log.append(("end", prompt))

        self.gen.generate = logged
        a, b = self.make_job("2 7 3"), self.make_job("5 1")
        self.worker.submit(a)
        self.worker.submit(b)
        await self.collect(a)
        await self.collect(b)
        self.assertEqual(log, [("start", "2 7 3"), ("end", "2 7 3"), ("start", "5 1"), ("end", "5 1")])


if __name__ == "__main__":
    unittest.main()
