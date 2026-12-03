"""Deterministic BDD100K ingestion and dataset integrity checks.

No images or annotations are downloaded by this module. Dataset users must obtain
the data through the publisher and follow its dataset terms independently of the
license for this repository's code.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import tempfile
from typing import Any


LABELS = frozenset({
    "pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle",
    "bicycle", "traffic light", "traffic sign",
})
_ALIASES = {"person": "pedestrian", "bike": "bicycle", "motor": "motorcycle"}
_SPLITS = {"train", "validation", "test"}


def _relative_image_path(value: Any) -> PurePosixPath:
    """Reject unsafe paths before resolving anything on the filesystem."""
    if not isinstance(value, str) or not value.strip() or "\\" in value:
        raise ValueError("image_path must be a nonempty relative POSIX path")
    path = PurePosixPath(value)
    if (path.is_absolute() or PureWindowsPath(value).drive or
            ".." in path.parts or path.as_posix() in {".", ""}):
        raise ValueError(f"unsafe image path: {value!r}")
    return path


def _image_file(images_root: Path, relative_path: PurePosixPath) -> Path:
    root = images_root.resolve()
    resolved = root.joinpath(*relative_path.parts).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"image path escapes images_root: {relative_path}")
    return resolved


def _file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_dimensions(width: Any, height: Any) -> bool:
    return all(isinstance(v, int) and not isinstance(v, bool) and v > 0
               for v in (width, height))


def _valid_box(box: Any, width: int, height: int) -> bool:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    try:
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(v) for v in box):
            return False
    except OverflowError:
        return False
    x1, y1, x2, y2 = box
    return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


def _record_errors(record: Any) -> list[str]:
    if not isinstance(record, dict):
        return ["record must be an object"]
    errors = []
    for key in ("id", "source_id"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            errors.append(f"{key} must be a nonempty string")
    try:
        _relative_image_path(record.get("image_path"))
    except ValueError as exc:
        errors.append(str(exc))
    digest = record.get("sha256")
    if (not isinstance(digest, str) or len(digest) != 64 or
            any(c not in "0123456789abcdef" for c in digest)):
        errors.append("sha256 must contain 64 lowercase hexadecimal characters")
    if not isinstance(record.get("split"), str) or record["split"] not in _SPLITS:
        errors.append("split must be train, validation, or test")
    dimensions_valid = _valid_dimensions(record.get("width"), record.get("height"))
    if not dimensions_valid:
        errors.append("width and height must be positive integers")
    if not isinstance(record.get("attributes"), dict):
        errors.append("attributes must be an object")
    objects = record.get("objects")
    if not isinstance(objects, list):
        errors.append("objects must be a list")
    else:
        for index, obj in enumerate(objects):
            if (not isinstance(obj, dict) or not isinstance(obj.get("label"), str)
                    or obj["label"] not in LABELS):
                errors.append(f"objects[{index}] has an unsupported label")
            elif dimensions_valid and not _valid_box(
                    obj.get("bbox"), record["width"], record["height"]):
                errors.append(f"objects[{index}] has an invalid bounding box")
    return errors


def _write_atomic(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="\n", delete=False,
                dir=path.parent, prefix=f".{path.name}.", suffix=".tmp") as target:
            temporary = Path(target.name)
            for record in records:
                target.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare_bdd(
    labels_path: Path,
    images_root: Path,
    output_path: Path,
    split: str,
    limit: int | None = None,
    *,
    image_prefix: str = "",
) -> dict:
    """Convert one native BDD100K split to a validated, deduplicated JSONL.

    ``images_root`` is a common image root, with an optional ``image_prefix``
    such as ``train`` or ``val`` locating a native split. A limit selects the first N annotation
    records in filename order, before filtering; it never reallocates splits.
    Invalid annotations reject their entire image, avoiding accidental conversion
    of a positive example into an apparently negative one. Unsafe paths and
    duplicate IDs are fatal, and an existing output remains untouched on failure.
    """
    from PIL import Image, UnidentifiedImageError

    labels_path, images_root, output_path = map(Path, (labels_path, images_root, output_path))
    if output_path.resolve() == labels_path.resolve():
        raise ValueError("output must not overwrite the source labels")
    prefix = _relative_image_path(image_prefix) if image_prefix else None
    split = "validation" if split == "val" else split
    if split not in _SPLITS:
        raise ValueError("split must be train, validation, or test")
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
        raise ValueError("limit must be a positive integer")
    if not images_root.is_dir():
        raise ValueError(f"images_root is not a directory: {images_root}")
    with labels_path.open(encoding="utf-8-sig") as source:
        entries = json.load(source)
    if not isinstance(entries, list):
        raise ValueError("BDD detection labels must be a JSON array")
    if not all(isinstance(entry, dict) for entry in entries):
        raise ValueError("every BDD annotation record must be an object")

    # Validate paths and IDs for the entire input, even beyond a subset limit.
    seen_ids = set()
    for entry in entries:
        if isinstance(entry.get("name"), str) and entry["name"].strip():
            native_relative = _relative_image_path(entry["name"])
            relative = prefix / native_relative if prefix else native_relative
            _image_file(images_root, relative)  # Also blocks symlink escapes.
            image_id = native_relative.with_suffix("").as_posix()
            if image_id in seen_ids:
                raise ValueError(f"duplicate image ID in BDD input: {image_id}")
            seen_ids.add(image_id)
        declared_split = entry.get("split")
        if declared_split is not None:
            declared_split = "validation" if declared_split == "val" else declared_split
            if declared_split != split:
                raise ValueError(f"declared split {declared_split!r} conflicts with {split!r}")

    selected = sorted(entries, key=lambda entry: str(entry.get("name", "")))
    if limit is not None:
        selected = selected[:limit]
    rejected: Counter[str] = Counter()
    rejection_examples: list[dict] = []
    records: list[dict] = []
    retained_hashes: set[str] = set()

    def reject(name: Any, reason: str) -> None:
        rejected[reason] += 1
        if len(rejection_examples) < 20:
            rejection_examples.append({"name": name, "reason": reason})

    for entry in selected:
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            reject(name, "missing_name")
            continue
        native_relative = _relative_image_path(name)
        relative = prefix / native_relative if prefix else native_relative
        image_path = _image_file(images_root, relative)
        if not image_path.is_file():
            reject(name, "missing_image")
            continue
        try:
            with Image.open(image_path) as image:
                width, height = image.size
                orientation = image.getexif().get(274, 1)
                # Decode all pixels: metadata-only opening can miss truncated
                # images, and PNG getexif() invalidates Pillow's verify() API.
                image.load()
            if orientation not in (1, None):
                reject(name, "exif_orientation")
                continue
        except (OSError, ValueError, SyntaxError, UnidentifiedImageError, Image.DecompressionBombError):
            reject(name, "unreadable_image")
            continue

        raw_objects = entry.get("labels")
        if not isinstance(raw_objects, list):
            reject(name, "missing_labels")
            continue
        objects = []
        bad_reason = None
        for raw in raw_objects:
            if not isinstance(raw, dict):
                bad_reason = "malformed_annotation"
                break
            label = raw.get("category")
            label = _ALIASES.get(label, label) if isinstance(label, str) else None
            if label not in LABELS:
                bad_reason = "unsupported_label"
                break
            box = raw.get("box2d")
            if not isinstance(box, dict):
                bad_reason = "invalid_box"
                break
            bbox = [box.get(key) for key in ("x1", "y1", "x2", "y2")]
            if not _valid_box(bbox, width, height):
                bad_reason = "invalid_box"
                break
            objects.append({"label": label, "bbox": [float(v) for v in bbox]})
        if bad_reason:
            reject(name, bad_reason)
            continue
        attributes = entry.get("attributes", {})
        if not isinstance(attributes, dict):
            reject(name, "invalid_attributes")
            continue
        source_id = entry.get("videoName", entry.get("video_name", native_relative.stem))
        if not isinstance(source_id, str) or not source_id.strip():
            reject(name, "invalid_source_id")
            continue
        digest = _file_hash(image_path)
        if digest in retained_hashes:
            reject(name, "duplicate_content")
            continue
        records.append({
            "id": native_relative.with_suffix("").as_posix(),
            "image_path": relative.as_posix(),
            "sha256": digest,
            "width": width,
            "height": height,
            "split": split,
            "source_id": source_id,
            "attributes": attributes,
            "objects": objects,
        })
        retained_hashes.add(digest)

    _write_atomic(output_path, records)
    return {
        "input_records": len(entries),
        "considered_records": len(selected),
        "written_records": len(records),
        "skipped_records": sum(rejected.values()),
        "skipped_reasons": dict(sorted(rejected.items())),
        "rejection_examples": rejection_examples,
        "duplicates_removed": rejected["duplicate_content"],
        "split": split,
        "image_prefix": prefix.as_posix() if prefix else "",
        "output_path": str(output_path),
    }


def audit_manifests(paths: list[Path], images_root: Path | None = None) -> dict:
    """Inspect schema, split leakage, duplicate content, and optional file hashes.

    Returns ``ok=False`` with structured errors on integrity failures. Callers
    should return a nonzero process status in that case. ``images_root`` must be
    the common root from which *all* manifests' image_path values resolve; omit
    it to audit split manifests with separate image roots, then verify each
    individually with its own image root.
    """
    paths = [Path(path) for path in paths]
    if not paths:
        raise ValueError("at least one manifest is required")
    root = Path(images_root) if images_root is not None else None
    errors: list[dict] = []
    splits: Counter[str] = Counter()
    leakage: Counter[str] = Counter({"id": 0, "sha256": 0, "source_id": 0})
    seen: dict[str, dict[str, dict[str, tuple[str, int]]]] = {
        "id": {}, "sha256": {}, "source_id": {},
    }
    duplicate_content_within_split = 0
    count = 0

    def error(code: str, manifest: Path, line: int, record: Any, detail: str) -> None:
        errors.append({
            "code": code, "manifest": str(manifest), "line": line,
            "id": record.get("id") if isinstance(record, dict) else None,
            "detail": detail,
        })

    for manifest in paths:
        with manifest.open(encoding="utf-8-sig") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                count += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    error("invalid_json", manifest, line_number, {}, str(exc))
                    continue
                issues = _record_errors(record)
                if issues:
                    error("invalid_record", manifest, line_number, record, "; ".join(issues))
                    continue
                split = record["split"]
                splits[split] += 1
                for key in ("id", "sha256", "source_id"):
                    value = record[key]
                    previous = seen[key].setdefault(value, {})
                    for previous_split, (previous_manifest, previous_line) in previous.items():
                        if previous_split != split:
                            leakage[key] += 1
                            error(f"{key}_leakage", manifest, line_number, record,
                                  f"also in {previous_split}: {previous_manifest}:{previous_line}")
                        elif key == "sha256":
                            duplicate_content_within_split += 1
                            error("duplicate_content", manifest, line_number, record,
                                  f"same image bytes as {previous_manifest}:{previous_line}")
                        elif key == "id":
                            error("duplicate_id", manifest, line_number, record,
                                  f"also at {previous_manifest}:{previous_line}")
                    previous.setdefault(split, (str(manifest), line_number))
                if root is not None:
                    try:
                        image = _image_file(root, _relative_image_path(record["image_path"]))
                        if not image.is_file():
                            error("missing_image", manifest, line_number, record, str(image))
                        elif _file_hash(image) != record["sha256"]:
                            error("hash_mismatch", manifest, line_number, record, str(image))
                    except (OSError, ValueError) as exc:
                        error("invalid_image_path", manifest, line_number, record, str(exc))

    if count == 0:
        errors.append({"code": "empty_dataset", "detail": "no manifest records found"})
    return {
        "ok": not errors,
        "records": count,
        "valid_records": sum(splits.values()),
        "splits": dict(sorted(splits.items())),
        "duplicate_content_within_split": duplicate_content_within_split,
        "leakage": dict(leakage),
        "files_verified": root is not None,
        "errors": errors,
    }
