"""Load tester helpers and a closed-loop run against the tiny in-process app."""

from tempfile import TemporaryDirectory
import unittest

import httpx

from bench.load_test import parse_sse, percentile, run_level
from engine.server import create_app
from engine.worker import EngineWorker

from tiny_model import build_tiny_model, make_generator


class LoadTestHelpers(unittest.TestCase):
    def test_percentile(self):
        values = [1, 2, 3, 4]
        self.assertEqual(percentile(values, 50), 2.5)
        self.assertEqual(percentile(values, 0), 1)
        self.assertEqual(percentile(values, 100), 4)
        self.assertAlmostEqual(percentile(values, 99), 3.97)
        self.assertIsNone(percentile([], 50))

    def test_parse_sse(self):
        lines = ['data: {"text": "a"}', '', 'event: done', 'data: {"finish_reason": "length"}', '']
        self.assertEqual(list(parse_sse(lines)),
                         [("message", {"text": "a"}), ("done", {"finish_reason": "length"})])


class RunLevelTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.cfg, cls.model = build_tiny_model(cls.directory.name)

    def setUp(self):
        gen = make_generator(self.cfg, self.model)
        worker = EngineWorker(gen)
        worker.start()
        self.addCleanup(worker.stop)
        self.app = create_app(worker, gen, model_name="tiny", device="cpu")

    async def run_load(self, body, concurrency, total_requests):
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await run_level(client, "http://test", body, concurrency, total_requests)

    async def test_run_level_against_tiny_app(self):
        body = {"prompt": "2 7 3", "max_tokens": 4, "temperature": 0}
        result = await self.run_load(body, concurrency=3, total_requests=7)
        self.assertEqual(result["concurrency"], 3)
        self.assertEqual(result["requests_ok"], 7)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(len(result["requests"]), 7)
        self.assertTrue(all(r["completion_tokens"] == 4 for r in result["requests"]))
        self.assertGreaterEqual(result["latency_ms"]["p50"], result["ttft_ms"]["p50"])
        self.assertGreater(result["output_tok_per_s"], 0)

    async def test_errors_counted_not_measured(self):
        body = {"prompt": "2 7 3", "max_tokens": 30, "temperature": 0}
        result = await self.run_load(body, concurrency=2, total_requests=4)
        self.assertEqual(result["errors"], 4)
        self.assertEqual(result["requests_ok"], 0)
        self.assertIsNone(result["latency_ms"]["p50"])
        self.assertIsNone(result["ttft_ms"]["p99"])


if __name__ == "__main__":
    unittest.main()
