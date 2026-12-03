"""Wall-clock serving benchmark; no simulated or inferred GPU measurements."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import math
from pathlib import Path
from time import perf_counter


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def run_benchmark(
    provider, records: list[dict], images_root: Path,
    concurrency: int = 1, warmup: int = 1,
) -> dict:
    """Annotate each supplied record once, without the job cache or retries.

    To repeat requests, pass an explicitly repeated record list. Latencies
    include image reading, hashing, encoding, network and output validation.
    Warmup requests are excluded and a failed warmup aborts the benchmark.
    """
    if not records:
        raise ValueError("Benchmark requires at least one record")
    if (not isinstance(concurrency, int) or isinstance(concurrency, bool)
            or not 1 <= concurrency <= 64):
        raise ValueError("concurrency must be an integer between 1 and 64")
    if not isinstance(warmup, int) or isinstance(warmup, bool) or not 0 <= warmup <= 100:
        raise ValueError("warmup must be an integer between 0 and 100")
    for index in range(warmup):
        try:
            provider.annotate(records[index % len(records)], images_root)
        except Exception as exc:
            category = getattr(exc, "category", type(exc).__name__)
            raise RuntimeError(f"Warmup failed ({category}); no measured run was produced") from None

    def request(index_record):
        index, record = index_record
        started = perf_counter()
        try:
            provider.annotate(record, images_root)
            return {"request_index": index, "id": record["id"], "ok": True,
                    "latency_seconds": perf_counter() - started}
        except Exception as exc:
            return {"request_index": index, "id": record.get("id"), "ok": False,
                    "latency_seconds": perf_counter() - started,
                    "error_category": getattr(exc, "category", type(exc).__name__)}

    started_at = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(request, item) for item in enumerate(records)]
        results = [future.result() for future in as_completed(futures)]
    elapsed = perf_counter() - started
    results.sort(key=lambda result: result["request_index"])
    successful = [item["latency_seconds"] for item in results if item["ok"]]
    failures = [item for item in results if not item["ok"]]
    identity = provider.cache_identity() if hasattr(provider, "cache_identity") else {"backend": type(provider).__name__}
    return {
        "schema_version": 1,
        "measurement_type": "real_requests",
        "started_at": started_at,
        "provider": identity,
        "concurrency": concurrency,
        "warmup_requests_excluded": warmup,
        "requests": len(records),
        "successful_requests": len(successful),
        "failed_requests": len(failures),
        "error_rate": len(failures) / len(records),
        "elapsed_seconds": elapsed,
        "successful_requests_per_second": len(successful) / elapsed,
        "successful_latency_seconds": {
            "p50": _percentile(successful, 0.50),
            "p95": _percentile(successful, 0.95),
            "mean": sum(successful) / len(successful) if successful else None,
        },
        "errors_by_category": dict(Counter(item["error_category"] for item in failures)),
        "samples": results,
        "scope": "Client end-to-end annotation requests; excludes model loading and warmup. No cache or retries.",
        "quality_metrics": "Not measured here; evaluate predictions against reference annotations separately.",
        "gpu_metrics": None,
    }
