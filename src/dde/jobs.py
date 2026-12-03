"""Crash-resumable annotation jobs with content-addressed SQLite caching."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from dde.io import read_jsonl, sha256_file, write_jsonl
from dde.schema import safe_image_path, validate_objects, validate_record


def annotate_manifest(manifest_path: Path, images_root: Path, output_path: Path,
                      provider, cache_path: Path, max_attempts: int = 3) -> dict:
    if not 1 <= max_attempts <= 10:
        raise ValueError("max_attempts must be between 1 and 10")
    paths = [Path(p) for p in (manifest_path, output_path, cache_path)]
    for index, path in enumerate(paths):
        for other in paths[:index]:
            if path.resolve() == other.resolve() or (path.exists() and other.exists() and path.samefile(other)):
                raise ValueError("manifest, predictions and cache paths must be distinct")
    records = [validate_record(r) for r in read_jsonl(manifest_path)]
    if not records:
        raise ValueError("annotation manifest must not be empty")
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("duplicate manifest IDs")
    identity = provider.cache_identity()
    # Pin a server-side model revision in this identity for reproducible experiments.
    signature = json.dumps(identity, sort_keys=True, allow_nan=False)
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"records": len(records), "completed": 0, "cached": 0,
              "requests": 0, "failures": [], "provider": identity,
              "manifest_sha256": sha256_file(manifest_path),
              "started_at": datetime.now(timezone.utc).isoformat()}
    start = time.perf_counter()
    with closing(sqlite3.connect(cache_path)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE IF NOT EXISTS annotations (cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL)")

        def predictions():
            for record in records:
                path = safe_image_path(images_root, record["image_path"])
                if sha256_file(path) != record["sha256"]:
                    raise ValueError(f"image content changed for {record['id']}; regenerate the manifest")
                cache_key = hashlib.sha256(json.dumps(
                    [record["sha256"], record["width"], record["height"], signature],
                    sort_keys=True).encode()).hexdigest()
                cached = connection.execute("SELECT payload FROM annotations WHERE cache_key=?", (cache_key,)).fetchone()
                if cached:
                    prediction = json.loads(cached[0])
                    prediction["objects"] = validate_objects(prediction["objects"], record["width"], record["height"])
                    prediction["id"] = record["id"]
                    report["cached"] += 1
                else:
                    prediction = None
                    for attempt in range(max_attempts):
                        report["requests"] += 1
                        try:
                            candidate = provider.annotate(record, images_root)
                            if candidate.get("id") != record["id"]:
                                raise ValueError("provider returned a mismatched image ID")
                            candidate["objects"] = validate_objects(candidate.get("objects"), record["width"], record["height"])
                            encoded = json.dumps(candidate, sort_keys=True, allow_nan=False)
                            connection.execute("INSERT OR REPLACE INTO annotations VALUES (?, ?)", (cache_key, encoded))
                            connection.commit()  # Completed images survive interruptions.
                            prediction = candidate
                            break
                        except Exception as exc:
                            # Exception text can contain upstream credentials or image data.
                            if attempt + 1 == max_attempts:
                                report["failures"].append({"id": record["id"], "error_type": type(exc).__name__, "attempts": max_attempts})
                            else:
                                time.sleep(min(2 ** attempt, 4))
                    if prediction is None:
                        continue
                report["completed"] += 1
                yield prediction

        write_jsonl(output_path, predictions())
    report["elapsed_seconds"] = time.perf_counter() - start
    report["ok"] = not report["failures"]
    return report
