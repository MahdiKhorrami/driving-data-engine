import threading
import unittest

from dde.benchmark import _percentile, run_benchmark
from dde.providers import ProviderError


class _Provider:
    def __init__(self):
        self.calls = 0
        self.lock = threading.Lock()

    def cache_identity(self):
        return {"backend": "test-server", "model": "fake-for-test-only"}

    def annotate(self, record, _root):
        with self.lock:
            self.calls += 1
        if record["id"] == "bad":
            raise ProviderError("invalid_output", "SECRET upstream payload must not be recorded")
        return {"id": record["id"], "objects": []}


class BenchmarkTests(unittest.TestCase):
    def test_warmup_excluded_and_failures_counted(self):
        provider = _Provider()
        with self.assertRaises(RuntimeError):
            run_benchmark(provider, [{"id": "ok"}, {"id": "bad"}, {"id": "ok"}],
                          ".", concurrency=2, warmup=2)
        self.assertEqual(provider.calls, 2)
        # warmup index 1 is intentionally failing: this must abort rather than
        # silently producing a partly warmed-up comparison.

    def test_successful_warmup_excluded(self):
        provider = _Provider()
        report = run_benchmark(provider, [{"id": "ok"}, {"id": "bad"}, {"id": "ok"}],
                               ".", concurrency=2, warmup=1)
        self.assertEqual(provider.calls, 4)
        self.assertEqual(report["requests"], 3)
        self.assertEqual(report["successful_requests"], 2)
        self.assertEqual(report["failed_requests"], 1)
        self.assertAlmostEqual(report["error_rate"], 1 / 3)
        self.assertEqual(report["errors_by_category"], {"invalid_output": 1})
        self.assertGreater(report["successful_requests_per_second"], 0)
        self.assertAlmostEqual(report["successful_requests_per_second"],
                               2 / report["elapsed_seconds"])
        self.assertEqual([x["request_index"] for x in report["samples"]], [0, 1, 2])
        self.assertNotIn("SECRET", str(report))
        self.assertIsNone(report["gpu_metrics"])

    def test_all_failures_have_no_fake_latency_statistics(self):
        report = run_benchmark(_Provider(), [{"id": "bad"}], ".", warmup=0)
        self.assertEqual(report["successful_requests_per_second"], 0)
        self.assertIsNone(report["successful_latency_seconds"]["p50"])
        self.assertIsNone(report["successful_latency_seconds"]["p95"])
        self.assertEqual(report["error_rate"], 1)

    def test_warmup_failure_does_not_leak_payload(self):
        with self.assertRaisesRegex(RuntimeError, r"Warmup failed \(invalid_output\)") as raised:
            run_benchmark(_Provider(), [{"id": "bad"}], ".", warmup=1)
        self.assertNotIn("SECRET", str(raised.exception))

    def test_configuration_rejected(self):
        for kwargs in [{"concurrency": 0}, {"concurrency": 65}, {"concurrency": True},
                       {"warmup": -1}, {"warmup": 101}, {"warmup": True}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_benchmark(_Provider(), [{"id": "ok"}], ".", **kwargs)
        with self.assertRaises(ValueError):
            run_benchmark(_Provider(), [], ".")

    def test_percentiles_use_linear_interpolation(self):
        self.assertIsNone(_percentile([], .95))
        self.assertEqual(_percentile([4], .95), 4)
        self.assertEqual(_percentile([1, 3], .50), 2)
        self.assertAlmostEqual(_percentile([1, 3], .95), 2.9)


if __name__ == "__main__":
    unittest.main()
