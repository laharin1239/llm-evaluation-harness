import tempfile
from concurrent.futures import ThreadPoolExecutor
import unittest
from pathlib import Path

from llm_eval_harness.providers import CachedProvider


class CountingProvider:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, prompt: str) -> str:
        self.calls += 1
        return f"answer:{prompt}"


class CacheTests(unittest.TestCase):
    def test_cached_generation_is_reused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            provider = CountingProvider()
            cache = CachedProvider(provider, Path(directory) / "cache.sqlite3")
            try:
                self.assertEqual(cache.generate("one"), "answer:one")
                self.assertEqual(cache.generate("one"), "answer:one")
                self.assertEqual(provider.calls, 1)
            finally:
                cache.close()

    def test_cache_namespace_separates_models(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "cache.sqlite3"
            first_provider = CountingProvider()
            second_provider = CountingProvider()
            first = CachedProvider(first_provider, database, namespace="model-a")
            second = CachedProvider(second_provider, database, namespace="model-b")
            try:
                self.assertEqual(first.generate("same prompt"), "answer:same prompt")
                self.assertEqual(second.generate("same prompt"), "answer:same prompt")
                self.assertEqual(first_provider.calls, 1)
                self.assertEqual(second_provider.calls, 1)
            finally:
                first.close()
                second.close()

    def test_cache_supports_parallel_distinct_generations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            provider = CountingProvider()
            cache = CachedProvider(provider, Path(directory) / "cache.sqlite3")
            try:
                with ThreadPoolExecutor(max_workers=4) as executor:
                    outputs = list(executor.map(cache.generate, ["a", "b", "c", "d"]))
                self.assertEqual(outputs, ["answer:a", "answer:b", "answer:c", "answer:d"])
                self.assertEqual(provider.calls, 4)
            finally:
                cache.close()


if __name__ == "__main__":
    unittest.main()
