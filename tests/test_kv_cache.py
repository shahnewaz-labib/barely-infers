"""Cache regression checks using a tiny deterministic Qwen2-shaped model.

Run: uv run python -m unittest discover -s tests -v
No model download or GPU is required.
"""

from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from engine.cache import KVCache
from engine.generator import GenerationParams, GenerationStats

from tiny_model import build_tiny_model, make_generator


class KVCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.cfg, cls.model = build_tiny_model(cls.directory.name)

    def test_cached_logits_match_full_forward_for_different_chunk_sizes(self):
        tokens = [2, 7, 3, 11, 5, 19, 4]
        expected = self.model.forward(tokens)
        for chunks in ([7], [1] * 7, [3, 1, 1, 2], [2, 3, 2]):
            with self.subTest(chunks=chunks):
                cache = KVCache(self.cfg.num_hidden_layers)
                actual, offset = [], 0
                for size in chunks:
                    actual.append(self.model.forward(tokens[offset:offset + size], cache))
                    offset += size
                    self.assertEqual(cache.length, offset)
                torch.testing.assert_close(torch.cat(actual), expected, atol=2e-5, rtol=2e-5)

    def test_causal_mask_does_not_expose_future_tokens(self):
        prefix = [2, 7, 3]
        torch.testing.assert_close(
            self.model.forward(prefix), self.model.forward(prefix + [11, 5])[:3],
            atol=2e-5, rtol=2e-5,
        )

    def test_cache_memory_grows_with_tokens_and_stores_only_kv_heads(self):
        cache = KVCache(2)
        self.assertEqual(cache.nbytes, 0)
        bytes_per_token = 2 * 2 * 2 * 4 * 4  # K/V * layers * KV heads * head dim * fp32
        for length, tokens in ((3, [1, 2, 3]), (4, [4])):
            self.model.forward(tokens, cache)
            self.assertEqual(cache.nbytes, length * bytes_per_token)
            for k, v in cache.layers:
                self.assertEqual(tuple(k.shape), (length, 8))
                self.assertEqual(k.shape, v.shape)

    def test_context_limit_and_empty_input_leave_cache_unchanged(self):
        cache = KVCache(2)
        self.model.forward([1] * 32, cache)
        old_layers = cache.layers
        with self.assertRaisesRegex(ValueError, "context exceeds"):
            self.model.forward([2], cache)
        with self.assertRaisesRegex(ValueError, "at least one token"):
            self.model.forward([], cache)
        self.assertEqual(cache.length, 32)
        self.assertIs(cache.layers, old_layers)
        with self.assertRaisesRegex(ValueError, "layer count"):
            self.model.forward([1], KVCache(1))
        with self.assertRaisesRegex(ValueError, "context exceeds"):
            self.model.forward([1] * 33)

    def make_generator(self):
        return make_generator(self.cfg, self.model)

    def test_generation_matches_and_processes_only_new_tokens(self):
        gen = self.make_generator()
        params = GenerationParams(max_new_tokens=6, temperature=0)
        expected = list(gen.generate("2 7 3", replace(params, use_kv_cache=False)))
        sizes = []
        forward = self.model.forward

        def record(tokens, cache=None):
            sizes.append(len(tokens))
            return forward(tokens, cache)

        with patch.object(self.model, "forward", side_effect=record):
            actual = list(gen.generate("2 7 3", params))
        self.assertEqual(actual, expected)
        self.assertEqual(sizes, [3, 1, 1, 1, 1, 1])
        self.assertEqual(list(gen.generate("2 7 3", params)), expected)

    def test_interleaved_generations_have_independent_caches(self):
        gen = self.make_generator()
        params = GenerationParams(max_new_tokens=4, temperature=0)
        a_expected = list(gen.generate("2 7", params))
        b_expected = list(gen.generate("11 3 5", params))
        a, b = gen.generate("2 7", params), gen.generate("11 3 5", params)
        a_actual, b_actual = [], []
        for _ in range(4):
            a_actual.append(next(a))
            b_actual.append(next(b))
        a.close()
        b.close()
        self.assertEqual(a_actual, a_expected)
        self.assertEqual(b_actual, b_expected)

    def test_generation_limits_and_eos(self):
        gen = self.make_generator()
        for cached in (True, False):
            params = GenerationParams(max_new_tokens=0, temperature=0, use_kv_cache=cached)
            self.assertEqual(list(gen.generate("2 7", params)), [])
            with self.assertRaisesRegex(ValueError, "prompt plus requested output"):
                list(gen.generate("2 7", replace(params, max_new_tokens=31)))
            with self.assertRaisesRegex(ValueError, "non-negative"):
                list(gen.generate("2 7", replace(params, max_new_tokens=-1)))
            with self.assertRaisesRegex(ValueError, "zero tokens"):
                list(gen.generate("", params))
            gen.eos_token_id = self.model.forward([2, 7])[-1].argmax().item()
            self.assertEqual(list(gen.generate("2 7", replace(params, max_new_tokens=4))), [])

    def test_cache_stats_at_token_limit_and_after_close(self):
        gen = self.make_generator()
        params = GenerationParams(max_new_tokens=4, temperature=0)
        stats = GenerationStats()
        result = list(gen.generate("2 7 3", params, stats=stats))
        self.assertEqual(len(result), 4)
        self.assertEqual(stats.kv_cache_peak_tokens, 6)  # prompt + outputs except last
        self.assertEqual(stats.kv_cache_peak_bytes, 6 * 128)

        stream = gen.generate("2 7 3", params, stats=stats)
        next(stream)
        stream.close()
        self.assertEqual(stats.kv_cache_peak_tokens, 3)
        self.assertEqual(stats.kv_cache_peak_bytes, 3 * 128)

    def test_cache_stats_for_eos_zero_budget_and_disabled_cache(self):
        gen = self.make_generator()
        params = GenerationParams(max_new_tokens=4, temperature=0)
        stats = GenerationStats()
        # EOS immediately after prefill: zero yielded tokens, but prompt is cached.
        gen.eos_token_id = self.model.forward([2, 7])[-1].argmax().item()
        self.assertEqual(list(gen.generate("2 7", params, stats=stats)), [])
        self.assertEqual(stats.kv_cache_peak_tokens, 2)
        self.assertEqual(stats.kv_cache_peak_bytes, 2 * 128)

        # EOS after one output requires caching that output before stopping.
        with patch("engine.generator.sample", side_effect=[3, gen.eos_token_id]):
            self.assertEqual(list(gen.generate("2 7", params, stats=stats)), [3])
        self.assertEqual(stats.kv_cache_peak_tokens, 3)
        self.assertEqual(stats.kv_cache_peak_bytes, 3 * 128)

        for overrides in ({"max_new_tokens": 0}, {"use_kv_cache": False}):
            stats = GenerationStats(kv_cache_peak_bytes=123, kv_cache_peak_tokens=123)
            list(gen.generate("2 7", replace(params, **overrides), stats=stats))
            self.assertEqual(stats.kv_cache_peak_tokens, 0)
            self.assertEqual(stats.kv_cache_peak_bytes, 0)

    def test_benchmark_reports_per_trial_cache_payload_and_median(self):
        from bench.bench_basic import bench

        gen = self.make_generator()
        gen.encode = lambda prompt: [2, 7, 3]
        for cached in (True, False):
            with patch("bench.bench_basic.Generator", return_value=gen):
                result = bench("cpu", 4, trials=2, use_kv_cache=cached)
            tokens = 6 if cached else 0
            mb = tokens * 128 / 1e6
            for trial in result["trials"]:
                self.assertEqual(trial["kv_cache_peak_tokens"], tokens)
                self.assertEqual(trial["kv_cache_peak_mb"], mb)
            self.assertEqual(result["median"]["kv_cache_peak_tokens"], tokens)
            self.assertEqual(result["median"]["kv_cache_peak_mb"], mb)


if __name__ == "__main__":
    unittest.main()
