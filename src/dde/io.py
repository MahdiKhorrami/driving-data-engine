"""Strict JSONL and atomic output helpers."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable, Iterator


def _reject_constant(value: str):
    raise ValueError(f"non-finite JSON value: {value}")


def read_jsonl(path: Path) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line, parse_constant=_reject_constant)
                if not isinstance(value, dict):
                    raise ValueError("expected a JSON object")
            except (ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{number}: invalid JSONL: {exc}") from exc
            yield value


def _atomic_text(path: Path, chunks: Iterable[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            for chunk in chunks:
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    _atomic_text(path, (json.dumps(record, sort_keys=True, allow_nan=False) + "\n" for record in records))


def write_json(path: Path, value: dict) -> None:
    _atomic_text(path, [json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
