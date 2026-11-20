"""HTTP API over the engine worker, exercised with the tiny CPU model."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from engine.generator import GenerationParams
from engine.server import TextStream, build_parser, create_app, next_event, stream_events
from engine.worker import EngineWorker, Job

from tiny_model import build_tiny_model, make_generator

BODY = {"prompt": "2 7 3", "max_tokens": 5, "temperature": 0}


def parse_sse(lines):
    """Return [(event, data)] from SSE lines; unnamed events are "message"."""
    events, name = [], "message"
    for line in lines:
        if line.startswith("event: "):
            name = line[len("event: "):]
        elif line.startswith("data: "):
            events.append((name, json.loads(line[len("data: "):])))
            name = "message"
    return events


class LiveRequest:
    async def is_disconnected(self):
        return False


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.cfg, cls.model = build_tiny_model(cls.directory.name)

    def setUp(self):
        self.gen = make_generator(self.cfg, self.model)
        self.worker, self.client = self.start_server()

    def start_server(self, **worker_kwargs):
        worker = EngineWorker(self.gen, **worker_kwargs)
        worker.start()
        self.addCleanup(worker.stop)
        app = create_app(worker, self.gen, model_name="tiny", device="cpu")
        return worker, TestClient(app)

    def expected_text(self, prompt, max_tokens):
        params = GenerationParams(max_new_tokens=max_tokens, temperature=0)
        return self.gen.decode(list(self.gen.generate(prompt, params)))

    def gate_forward(self):
        gate, started = threading.Event(), threading.Event()
        forward = self.model.forward

        def blocking(tokens, cache=None):
            started.set()
            gate.wait(10)
            return forward(tokens, cache)

        patcher = patch.object(self.model, "forward", side_effect=blocking)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(gate.set)
        return gate, started

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(),
                         {"status": "ok", "model": "tiny", "device": "cpu", "queue_depth": 0})

    def test_generate_happy_path(self):
        response = self.client.post("/v1/generate", json=BODY)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["text"], self.expected_text("2 7 3", 5))
        self.assertEqual(data["finish_reason"], "length")
        self.assertEqual(data["usage"], {"prompt_tokens": 3, "completion_tokens": 5})
        for key in ("queue_ms", "service_ms", "total_ms"):
            self.assertGreaterEqual(data["timing"][key], 0)

    def test_validation_422(self):
        for override in ({"prompt": ""}, {"max_tokens": 0}, {"max_tokens": 1025},
                         {"temperature": -0.1}, {"temperature": 2.1}, {"top_k": 0},
                         {"top_p": 0}, {"top_p": 1.1}):
            with self.subTest(override=override):
                response = self.client.post("/v1/generate", json={**BODY, **override})
                self.assertEqual(response.status_code, 422)

    def test_context_overflow_400(self):
        response = self.client.post("/v1/generate", json={**BODY, "prompt": "1 2 3", "max_tokens": 30})
        self.assertEqual(response.status_code, 400)
        self.assertIn("exceeds 32", response.json()["error"])
        response = self.client.post("/v1/generate", json={**BODY, "prompt": "1 2 3", "max_tokens": 29})
        self.assertEqual(response.status_code, 200)

    def test_whitespace_prompt_400(self):
        response = self.client.post("/v1/generate", json={**BODY, "prompt": "   "})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"error": "prompt encoded to zero tokens"})

    def test_internal_error_500_then_recovers(self):
        with patch.object(self.model, "forward", side_effect=RuntimeError("boom")), \
                self.assertLogs("engine.worker", level="ERROR"):
            response = self.client.post("/v1/generate", json=BODY)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"error": "internal error"})
        self.assertEqual(self.client.post("/v1/generate", json=BODY).status_code, 200)

    def test_queue_full_503(self):
        worker, client = self.start_server(max_queue=1)
        gate, started = self.gate_forward()
        body = {**BODY, "max_tokens": 1}
        with ThreadPoolExecutor(2) as pool:
            running = pool.submit(client.post, "/v1/generate", json=body)
            self.assertTrue(started.wait(10))
            waiting = pool.submit(client.post, "/v1/generate", json=body)
            deadline = time.monotonic() + 10
            while worker.queue_depth < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            response = client.post("/v1/generate", json=body)
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json(), {"error": "server busy"})
            gate.set()
            self.assertEqual(running.result(10).status_code, 200)
            self.assertEqual(waiting.result(10).status_code, 200)

    def test_concurrent_requests_get_own_text(self):
        prompts = ["2 7 3", "5 1"]
        with ThreadPoolExecutor(2) as pool:
            responses = list(pool.map(
                lambda p: self.client.post("/v1/generate", json={**BODY, "prompt": p, "max_tokens": 4}),
                prompts))
        for prompt, response in zip(prompts, responses):
            self.assertEqual(response.json()["text"], self.expected_text(prompt, 4))

    def test_disconnect_while_waiting_cancels(self):
        class GoneRequest:
            async def is_disconnected(self):
                return True

        async def scenario():
            job = Job(prompt="2 7 3", params=GenerationParams(), loop=asyncio.get_running_loop(),
                      out=asyncio.Queue())
            event = await next_event(job, GoneRequest(), poll_s=0.01)
            return job, event

        job, event = asyncio.run(scenario())
        self.assertIsNone(event)
        self.assertTrue(job.cancel.is_set())

    def test_stream_matches_complete(self):
        with self.client.stream("POST", "/v1/generate_stream", json=BODY) as response:
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
            events = parse_sse(response.iter_lines())
        *deltas, (name, done) = events
        self.assertEqual(name, "done")
        self.assertTrue(all(n == "message" and set(d) == {"text"} for n, d in deltas))
        complete = self.client.post("/v1/generate", json=BODY).json()["text"]
        self.assertEqual("".join(d["text"] for _, d in deltas), complete)
        self.assertEqual(done["finish_reason"], "length")
        self.assertEqual(done["usage"], {"prompt_tokens": 3, "completion_tokens": 5})
        self.assertEqual(set(done["timing"]), {"queue_ms", "service_ms", "total_ms"})

    def test_stream_errors_are_plain_json(self):
        response = self.client.post("/v1/generate_stream", json={**BODY, "max_tokens": 30})
        self.assertEqual(response.status_code, 400)
        self.assertTrue(response.headers["content-type"].startswith("application/json"))
        self.assertIn("exceeds 32", response.json()["error"])

    def test_text_stream_holds_partial_characters(self):
        texts = {(1,): "a\ufffd", (1, 2): "a\u00e9", (1, 2, 3): "a\u00e9b"}
        stream = TextStream(lambda ids: texts[tuple(ids)])
        self.assertEqual([stream.push(1), stream.push(2), stream.push(3)], ["", "a\u00e9", "b"])
        self.assertEqual(stream.flush(), "")

    def test_closing_stream_sets_cancel(self):
        async def scenario():
            job = Job(prompt="2 7 3", params=GenerationParams(), loop=asyncio.get_running_loop(),
                      out=asyncio.Queue())
            job.out.put_nowait(("token", 4))
            events = stream_events(job, LiveRequest(), self.gen, ("token", 3),
                                   prompt_tokens=3, started_at=time.perf_counter())
            first = await anext(events)
            await events.aclose()
            return job, first

        job, first = asyncio.run(scenario())
        self.assertEqual(first, 'data: {"text": "3"}\n\n')
        self.assertTrue(job.cancel.is_set())

    def test_parser_defaults(self):
        args = build_parser().parse_args([])
        self.assertEqual(
            (args.model, args.device, args.host, args.port, args.max_queue),
            ("Qwen/Qwen2.5-0.5B-Instruct", "mps", "127.0.0.1", 8000, 64),
        )


if __name__ == "__main__":
    unittest.main()
